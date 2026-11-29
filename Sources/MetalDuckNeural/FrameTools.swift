import CoreVideo
import Foundation
import Metal
import MetalPerformanceShaders
import Vision

/// The optical flow between two captures, as Vision reports it: two-channel half-float
/// buffers of vectors in pixels of the buffer. `forward` leads from the older frame to
/// the newer one, `backward` the other way.
public struct NeuralFlow: @unchecked Sendable {
    public let forward: CVPixelBuffer
    public let backward: CVPixelBuffer
    /// The capture the flow starts from.
    public let olderStamp: Double
}

struct FrameToolsError: Error, LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

/// The GPU work around the networks: scaling captures down, and laying what a network
/// changed in a small copy back over the full-size capture. Used from one task at a time.
final class FrameTools {
    private let device: any MTLDevice
    private let queue: any MTLCommandQueue
    private let cache: CVMetalTextureCache
    private let lanczos: MPSImageLanczosScale
    private let bilinear: MPSImageBilinearScale
    private let compositePipeline: any MTLComputePipelineState
    private var pools: [String: CVPixelBufferPool] = [:]

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw FrameToolsError("Metal is unavailable")
        }
        var cache: CVMetalTextureCache?
        guard CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache) == kCVReturnSuccess, let cache else {
            throw FrameToolsError("Could not create a texture cache")
        }
        self.device = device
        self.queue = queue
        self.cache = cache
        lanczos = MPSImageLanczosScale(device: device)
        bilinear = MPSImageBilinearScale(device: device)
        let library = try device.makeLibrary(source: Self.source, options: nil)
        guard let function = library.makeFunction(name: "composite") else {
            throw FrameToolsError("Missing the composite kernel")
        }
        compositePipeline = try device.makeComputePipelineState(function: function)
    }

    /// `buffer` at another size. `sharp` filters properly for a picture a network will
    /// read; otherwise a cheap bilinear pass, which is what optical flow is given.
    func scaled(_ buffer: CVPixelBuffer, width: Int, height: Int, sharp: Bool) throws -> CVPixelBuffer {
        let output = try makeBuffer(width: width, height: height)
        let source = try texture(for: buffer, writable: false)
        let destination = try texture(for: output, writable: true)
        guard let commands = queue.makeCommandBuffer() else { throw FrameToolsError("No command buffer") }
        if sharp {
            lanczos.encode(commandBuffer: commands, sourceTexture: source.texture, destinationTexture: destination.texture)
        } else {
            bilinear.encode(commandBuffer: commands, sourceTexture: source.texture, destinationTexture: destination.texture)
        }
        try run(commands, keeping: [source.backing, destination.backing])
        return output
    }

    /// The full-size capture plus what the network changed: `rendered - reduced`, both at
    /// the network's size, scaled up smoothly and added. Detail the capture already has
    /// stays as sharp as it was; the network's relighting comes along at its own size.
    ///
    /// With `split`, the left half is the untouched capture and a thin line marks the seam.
    ///
    /// `movedBy` carries the change over from an earlier frame: `reduced` and `rendered`
    /// are that frame's, and the flow (from `full`'s frame back to it, in pixels of the
    /// flow buffer) says where each spot of the picture was then.
    func composite(
        full: CVPixelBuffer,
        reduced: CVPixelBuffer,
        rendered: CVPixelBuffer,
        split: Bool,
        movedBy backwardFlow: CVPixelBuffer? = nil
    ) throws -> CVPixelBuffer {
        let width = CVPixelBufferGetWidth(full), height = CVPixelBufferGetHeight(full)
        let output = try makeBuffer(width: width, height: height)
        let base = try texture(for: full, writable: false)
        let before = try texture(for: reduced, writable: false)
        let after = try texture(for: rendered, writable: false)
        let destination = try texture(for: output, writable: true)
        guard let commands = queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder() else {
            throw FrameToolsError("No command buffer")
        }
        var parameters = SIMD4<UInt32>(split ? 1 : 0, UInt32(max(1, width / 800)), backwardFlow == nil ? 0 : 1, 0)
        // Without flow the kernel still needs a texture bound there; it does not read it.
        let flow = try backwardFlow.map { try texture(for: $0, format: .rg16Float, writable: false) }
        encoder.setComputePipelineState(compositePipeline)
        encoder.setTexture(flow?.texture ?? before.texture, index: 4)
        encoder.setTexture(base.texture, index: 0)
        encoder.setTexture(before.texture, index: 1)
        encoder.setTexture(after.texture, index: 2)
        encoder.setTexture(destination.texture, index: 3)
        encoder.setBytes(&parameters, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 0)
        let group = MTLSize(width: 16, height: 16, depth: 1)
        encoder.dispatchThreadgroups(
            MTLSize(width: (width + 15) / 16, height: (height + 15) / 16, depth: 1),
            threadsPerThreadgroup: group
        )
        encoder.endEncoding()
        try run(commands, keeping: [base.backing, before.backing, after.backing, destination.backing] + (flow.map { [$0.backing] } ?? []))
        return output
    }

    /// The size optical flow is computed at: the capture's shape, 800 px on its long side
    /// at most, even on both sides. The app's own flow uses the same rule.
    static func flowSize(width: Int, height: Int) -> (width: Int, height: Int) {
        let scale = min(1.0, 800.0 / Double(max(width, height)))
        return (
            max(2, Int((Double(width) * scale).rounded()) & ~1),
            max(2, Int((Double(height) * scale).rounded()) & ~1)
        )
    }

    /// Vision's optical flow in both directions, run side by side. Nil where revision 1,
    /// whose vectors are in pixels, is not offered.
    static func flow(older: CVPixelBuffer, newer: CVPixelBuffer, olderStamp: Double) throws -> NeuralFlow? {
        guard VNGenerateOpticalFlowRequest.supportedRevisions.contains(VNGenerateOpticalFlowRequestRevision1) else {
            return nil
        }
        final class Slots: @unchecked Sendable {
            var forward: CVPixelBuffer?
            var backward: CVPixelBuffer?
            var error: (any Error)?
        }
        let slots = Slots()
        let frames = [older, newer]
        nonisolated(unsafe) let unsafeFrames = frames
        DispatchQueue.concurrentPerform(iterations: 2) { index in
            let source = unsafeFrames[index], target = unsafeFrames[1 - index]
            let request = VNGenerateOpticalFlowRequest(targetedCVPixelBuffer: target)
            request.revision = VNGenerateOpticalFlowRequestRevision1
            request.computationAccuracy = .high
            request.outputPixelFormat = kCVPixelFormatType_TwoComponent16Half
            do {
                try VNImageRequestHandler(cvPixelBuffer: source, options: [:]).perform([request])
                let result = request.results?.first?.pixelBuffer
                if index == 0 { slots.forward = result } else { slots.backward = result }
            } catch {
                slots.error = error
            }
        }
        if let error = slots.error { throw error }
        guard let forward = slots.forward, let backward = slots.backward else {
            throw FrameToolsError("Vision returned no optical flow")
        }
        return NeuralFlow(
            forward: try surfaceBacked(forward), backward: try surfaceBacked(backward), olderStamp: olderStamp
        )
    }

    /// Vision's buffers usually sit on an IOSurface already, which is what the GPU import
    /// needs; one that does not is copied onto one.
    private static func surfaceBacked(_ buffer: CVPixelBuffer) throws -> CVPixelBuffer {
        if CVPixelBufferGetIOSurface(buffer) != nil { return buffer }
        let width = CVPixelBufferGetWidth(buffer), height = CVPixelBufferGetHeight(buffer)
        var copy: CVPixelBuffer?
        CVPixelBufferCreate(kCFAllocatorDefault, width, height, CVPixelBufferGetPixelFormatType(buffer), [
            kCVPixelBufferIOSurfacePropertiesKey: [:], kCVPixelBufferMetalCompatibilityKey: true,
        ] as CFDictionary, &copy)
        guard let copy else { throw FrameToolsError("Could not copy the optical flow") }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        CVPixelBufferLockBaseAddress(copy, [])
        defer {
            CVPixelBufferUnlockBaseAddress(copy, [])
            CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
        }
        guard let from = CVPixelBufferGetBaseAddress(buffer), let to = CVPixelBufferGetBaseAddress(copy) else {
            throw FrameToolsError("Could not copy the optical flow")
        }
        let fromRow = CVPixelBufferGetBytesPerRow(buffer), toRow = CVPixelBufferGetBytesPerRow(copy)
        for y in 0..<height {
            memcpy(to + y * toRow, from + y * fromRow, min(fromRow, toRow))
        }
        return copy
    }

    // MARK: - Private

    private func run(_ commands: any MTLCommandBuffer, keeping backing: [CVMetalTexture]) throws {
        commands.commit()
        commands.waitUntilCompleted()
        try withExtendedLifetime(backing) {
            if let error = commands.error { throw error }
        }
    }

    private func makeBuffer(width: Int, height: Int) throws -> CVPixelBuffer {
        let key = "\(width)x\(height)"
        if pools[key] == nil {
            var pool: CVPixelBufferPool?
            CVPixelBufferPoolCreate(kCFAllocatorDefault, nil, [
                kCVPixelBufferWidthKey: width, kCVPixelBufferHeightKey: height,
                kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
                kCVPixelBufferMetalCompatibilityKey: true,
                kCVPixelBufferIOSurfacePropertiesKey: [:],
            ] as CFDictionary, &pool)
            pools[key] = pool
            // Sizes change rarely; a handful of pools covers a session.
            if pools.count > 8 { pools = pools.filter { $0.key == key } }
        }
        var buffer: CVPixelBuffer?
        guard let pool = pools[key],
              CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &buffer) == kCVReturnSuccess,
              let buffer else {
            throw FrameToolsError("Could not allocate a \(key) picture")
        }
        return buffer
    }

    private func texture(
        for buffer: CVPixelBuffer,
        format: MTLPixelFormat = .bgra8Unorm,
        writable: Bool
    ) throws -> (texture: any MTLTexture, backing: CVMetalTexture) {
        let expected = format == .rg16Float ? kCVPixelFormatType_TwoComponent16Half : kCVPixelFormatType_32BGRA
        guard CVPixelBufferGetPixelFormatType(buffer) == expected else {
            throw FrameToolsError("Unexpected pixel format for a \(format == .rg16Float ? "flow" : "picture") buffer")
        }
        let usage: MTLTextureUsage = writable ? [.shaderRead, .shaderWrite] : [.shaderRead]
        var wrapped: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault, cache, buffer,
            [kCVMetalTextureUsage as String: usage.rawValue] as CFDictionary,
            format, CVPixelBufferGetWidth(buffer), CVPixelBufferGetHeight(buffer), 0, &wrapped
        )
        guard status == kCVReturnSuccess, let wrapped, let texture = CVMetalTextureGetTexture(wrapped) else {
            throw FrameToolsError("Could not wrap a picture as a texture (\(status))")
        }
        return (texture, wrapped)
    }

    private static let source = """
    #include <metal_stdlib>
    using namespace metal;

    kernel void composite(texture2d<float, access::read> full [[texture(0)]],
                          texture2d<float, access::sample> before [[texture(1)]],
                          texture2d<float, access::sample> after [[texture(2)]],
                          texture2d<float, access::write> result [[texture(3)]],
                          texture2d<float, access::sample> flow [[texture(4)]],
                          constant uint4 &parameters [[buffer(0)]],
                          uint2 position [[thread_position_in_grid]]) {
        uint width = result.get_width(), height = result.get_height();
        if (position.x >= width || position.y >= height) return;
        constexpr sampler smooth(filter::linear, address::clamp_to_edge);
        float3 base = full.read(position).rgb;
        float2 uv = (float2(position) + 0.5f) / float2(width, height);
        if (parameters.z != 0) {
            // Where this spot was in the frame the change was made for.
            float2 moved = flow.sample(smooth, uv).rg / float2(flow.get_width(), flow.get_height());
            if (all(isfinite(moved))) uv += moved;
        }
        float3 change = after.sample(smooth, uv).rgb - before.sample(smooth, uv).rgb;
        float3 colour = saturate(base + change);
        if (parameters.x != 0) {
            uint seam = width / 2;
            if (position.x < seam) colour = base;
            uint distance = position.x > seam ? position.x - seam : seam - position.x;
            if (distance < parameters.y) colour = float3(1.0f);
        }
        result.write(float4(colour, 1.0f), position);
    }
    """
}
