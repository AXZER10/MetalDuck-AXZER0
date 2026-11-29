import CoreGraphics
import CoreMedia
import CoreVideo
import Metal

struct CapturedFrame {
    let texture: MTLTexture
    let timestamp: CMTime
    let contentRect: CGRect
    // The physical screen coordinates where this frame should be displayed
    let targetRect: CGRect

    // Keep this reference alive for frames that come from CVMetalTexture wrappers.
    let backingTexture: CVMetalTexture?
    /// The first frame after a cut between shots. Nothing moves from the frame before it.
    var startsNewShot = false
    /// The captured picture itself, for the neural stages. Nil for frames they produced.
    var pixelBuffer: CVPixelBuffer? = nil
    /// The key the neural stages report results against: the capture's own timestamp.
    var stamp: Double { sourceStamp ?? CMTimeGetSeconds(timestamp) }
    var sourceStamp: Double? = nil
    /// When the capture reached the app, for frames that come back from the neural stages.
    var sourceArrival: CFTimeInterval? = nil
    /// Optical flow from the previous frame the neural stages handed back to this one.
    var neuralFlow: NeuralSharedFlow? = nil
}
