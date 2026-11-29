// swift-tools-version: 6.2
import PackageDescription

// The neural stages (DLSS 5 neural rendering, DLSS Frame Generation, RTX VSR) run through
// MLX-DLSS. They are built by default; METALDUCK_NEURAL=0 leaves them and MLX out, and the
// app then shows those options as unavailable.
let neural = Context.environment["METALDUCK_NEURAL"] != "0"

var dependencies: [Package.Dependency] = []
var kitDependencies: [Target.Dependency] = []
var targets: [Target] = []

if neural {
    dependencies.append(
        // Pinned to a commit: the project is young and its Swift API still moves.
        .package(
            url: "https://github.com/iamwavecut/MLX-DLSS",
            revision: "e6e030caabe5f023bf367dd8328718f7ef8fcf3e"
        )
    )
    dependencies.append(
        // MLX itself, for its memory controls. The version is the one MLX-DLSS pins.
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0")
    )
    kitDependencies.append("MetalDuckNeural")
    targets.append(
        // Everything that touches MLX. Its API is pixel buffers and plain values only.
        .target(
            name: "MetalDuckNeural",
            dependencies: [
                .product(name: "DLSSCore", package: "MLX-DLSS"),
                .product(name: "DLSSMLX", package: "MLX-DLSS"),
                .product(name: "DLSSMedia", package: "MLX-DLSS"),
                .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "Sources/MetalDuckNeural"
        )
    )
    targets.append(
        .testTarget(
            name: "MetalDuckNeuralTests",
            dependencies: [
                "MetalDuckNeural",
                // Only for the weight names and shapes the stand-in weight files need.
                .product(name: "DLSSMLX", package: "MLX-DLSS"),
            ]
        )
    )
}

let package = Package(
    name: "MetalDuck",
    platforms: [
        // 15.2: a filter from the system picker can say which window it holds.
        .macOS("15.2")
    ],
    products: [
        .executable(name: "MetalDuck", targets: ["MetalDuck"])
    ],
    dependencies: dependencies,
    targets: [
        // Everything except the entry point, so it can be tested.
        .target(
            name: "MetalDuckKit",
            dependencies: kitDependencies,
            path: "Sources/MetalDuck",
            resources: [
                .process("Assets"),
                // Copied as text: the app compiles Present.metal itself at launch. Processing
                // it would precompile it instead, which needs the Metal Toolchain to build
                // and leaves no source in the bundle to load.
                .copy("Rendering/Shaders")
            ]
        ),
        .executableTarget(
            name: "MetalDuck",
            dependencies: ["MetalDuckKit"],
            path: "Sources/MetalDuckApp"
        ),
        .testTarget(
            name: "MetalDuckKitTests",
            dependencies: ["MetalDuckKit"]
        )
    ] + targets
)
