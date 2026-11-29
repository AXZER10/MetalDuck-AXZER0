# Neural stages: DLSS 5, DLSS Frame Generation, RTX VSR

Three options run NVIDIA networks on the Mac through [MLX-DLSS](https://github.com/iamwavecut/MLX-DLSS), a third-party Apache-2.0 port to MLX and Metal. All three are off by default and none replaces what MetalDuck already does: each is one more choice in a dropdown.

MetalDuck ships no NVIDIA model. You prepare the files from your own NVIDIA libraries and point the app at them. This is not an NVIDIA product, and NVIDIA supports DLSS 5 only on RTX 50 hardware. The background, sources and licensing notes are in `docs/reports/dlss-metalfx-research.html`.

## The options

| Where | Option | What it does | File it needs |
| --- | --- | --- | --- |
| Neural Rendering › Model | **DLSS 5** | Redraws lighting and material detail in each captured frame, before frame generation and scaling | `NeuralRendering-Small.dlssmodel` (or the HT package) |
| Frame Generation › Engine | **DLSS Frame Gen** | NVIDIA's frame generation network builds the in-between frames. Pairs it has not finished in time use MetalDuck Flow | `framegen.safetensors` |
| Scaling › Upscaler | **RTX VSR 2×** | Doubles each picture with NVIDIA's video upscaler. MetalFX Spatial covers any scale left | `vsr.safetensors` |

Choose the files in **Settings › Neural models**. An option whose file is missing does nothing, and the status line says which file it wants.

## Preparing the files

Follow MLX-DLSS's README. In short, with Python 3.10 or later and your own copies of the NVIDIA libraries:

```sh
python3 -m pip install ./python          # in a checkout of MLX-DLSS
mlxdlss-weights all nvngx_dlssnr.dll weights/
mlxdlss-weights extract-fg nvngx_dlssg.dll weights/framegen.safetensors
mlxdlss-weights extract-vsr libnvidia-ngx-vsr.so.1.8.2 weights/vsr.safetensors
```

MetalDuck pins MLX-DLSS at commit `e6e030c`, which supports `nvngx_dlssnr.dll` 310.8.0.0 and 310.9.16.0, `nvngx_dlssg.dll` 310.8.0 and 310.9.16, and VSR 1.8.2. Extracted models keep NVIDIA's terms and must not be redistributed.

## How fast it is

DLSS Frame Gen, measured in this repository's tests on an M5 Pro (debug build, stand-in weights, buffers in and out included):

| Input | 2× | 4× |
| --- | --- | --- |
| 960×540 | about 10 ms per pair | about 12 ms |
| 1920×1080 | about 22 ms per pair | about 38 ms |

A 30 fps source leaves 33 ms per pair, so 1080p works at 2× and wants a smaller input for 4×.

DLSS 5, measured the same way with a real model (the larger HT network from `nvngx_dlssnr.dll` 310.8.0.0), optical flow included:

| Input | Per frame |
| --- | --- |
| 640×384 | about 32 ms |
| 1024×576 | about 54 ms |
| 1280×704 | about 77 ms |

### Network size

DLSS 5 does not have to read every pixel. **Neural Rendering › Network size** gives it a reduced copy of the capture (Half or Third per side) and lays what it changed, `rendered − reduced`, back over the full-size capture. The picture keeps the capture's own sharpness; the relighting is a little softer. Measured with the small network on an M5 Pro, on a 1716×1080 capture:

| Network size | Temporal off | Temporal on |
| --- | --- | --- |
| Full (1716×1080) | 62 ms | 78 ms |
| Half (858×540), the default | 26 ms | 40 ms |
| Third (572×360) | 23 ms | 37 ms |

With DLSS 5 on, Auto and Native capture inside **1920×1080** at Half and Third and inside **1280×720** at Full, and the scaler renders to at most 1920×1080; the overlay stretches that to the window. Manual uses the sizes you type. The network is never given less than 320 pixels on a side.

### One optical flow

Temporal needs the motion between frames. The pipeline computes it with Vision in exactly the form the app's own frame generation uses, and hands it back with each frame, so the app does not compute flow a second time for those pairs (`VisionFlowProvider.adopt`).

### Two steps that overlap

The pipeline runs as two tasks. The first readies a frame: its reduced copy and its optical flow, which need only Metal and Vision. The second runs the networks, and has MLX to itself. While the networks work on one frame the next is being readied, so the flow's time overlaps the network's. Both use the GPU, so the gain is partial, and when the source is faster than the pipeline each frame takes longer than it would alone.

### Network rate

**Every 2nd** runs DLSS 5 on every other captured frame. A frame between takes what the network changed last time (`rendered − reduced` of the frame before) and lays it over the new capture, read from where each spot of the picture was a frame ago according to the flow. It needs a reduced network or Compare, and Vision's pixel-unit flow; otherwise every frame runs the network. A cut always runs it.

Measured with the small network on an M5 Pro, 1716×1080 capture, Half size, frames offered faster than they can be done:

| Network rate | Temporal off | Temporal on |
| --- | --- | --- |
| Every frame | 48 frames a second | 42 |
| Every 2nd | 67 | 52 |

These vary a good deal from run to run with what else the GPU is doing; compare within a row. On a game render sliding 10 px a frame, a frame between differed from the frame the network itself would have made by 0.6 to 0.9 levels of 255, where the network changes the picture by about 6. Relighting can trail on fast motion and on parts of the picture that were hidden a frame earlier, so it is off by default.

### Tried and left out

- **Merging the GPU passes around the network.** Reducing, importing, writing and compositing take about 3 ms together; there is nothing worth merging.
- **A smaller cache for MLX.** MLX holds about 1 GB in use (the model and its history) and about 400 MB of freed buffers to reuse. Limiting the reuse to 256 MB cost about 3 ms a frame, and to 64 MB about 7 ms.
- **Cheaper optical flow.** Vision's flow takes about 5 ms a direction at 800 px, and neither a lower accuracy nor a smaller size made it faster on an M5 Pro.
- **A network size that adapts.** Third is barely faster than Half, so there is little to adapt between.

`METALDUCK_NEURAL_PROFILE=1` prints where each frame's time went.

### Tone, Structure and the 2× network

**Tone** and **Structure** are the network's own two inputs, which NVIDIA describes as lighting and colour, and as occlusion, reflections and the scattering in skin and cloth. Both run from 0 to 1, where 1 is the look's full strength. They only turn a part down: on a test render, 1.5 and 2 changed the picture less than 1 did, so nothing above 1 is offered. To favour texture, lower Tone and raise Detail; to favour relighting, lower Structure.

**Network size › 2×** gives the network the capture enlarged to twice its size per side, which is MLX-DLSS's "processing scale 2", and captures inside 960×540 to pay for it (about 90 ms for a 600×600 picture with the small network). MLX-DLSS found it brings out more on a full figure. On a close-up face it did less than Full here, with both networks: it is for pictures in which faces and cloth are small.

### Look, colour and Compare

**Look** picks MLX-DLSS's profile: Standard (strongest), Natural, Cinematic, or Neutral (tone and structure off). **Colour** scales the broad lighting change. **Compare** shows the untouched capture on the left half and DLSS 5 on the right.

When a stage is slower than the capture rate it works on the newest frame and skips the ones it missed, so the picture slows down instead of falling behind.

## What to expect from DLSS 5 on a capture

- It was trained on game renders. On film, anime or a desktop it may do little or the wrong thing.
- In a game it runs before the HUD is drawn. On a capture it sees the HUD, subtitles and text, and changes them too.
- Its motion comes from optical flow, not from the game, which shows as softening on fine moving detail. **Temporal › Off** skips the flow: faster, and it may flicker.
- The picture trails the source by the network's time on top of the usual delay.

## Building

The neural stages are in their own module, `MetalDuckNeural`, built by default. MLX's shaders need Apple's Metal Toolchain:

```sh
xcodebuild -downloadComponent MetalToolchain
swift build
```

To build without them, and without MLX or the toolchain:

```sh
METALDUCK_NEURAL=0 swift build
```

The three options stay in the menus of such a build and report that they are not in it.

## Testing

```sh
swift test --filter MetalDuckNeuralTests
```

The tests drive the pipeline with random weights of the right shapes. That checks the plumbing and gives real timings; it says nothing about picture quality. To time DLSS 5 with your own model:

```sh
METALDUCK_DLSS5_MODEL=/path/to/NeuralRendering-Small.dlssmodel swift test --filter testNeuralRenderingWithTheUsersModel
```

## How it fits in

`RendererCoordinator.ingest` hands each capture's pixel buffer to `NeuralStage`, which forwards it to `NeuralPipeline` on a task of its own. With DLSS 5 or RTX VSR on, the capture is not staged; the picture that comes back is, under the capture's timestamp, and the output delay grows by the measured time. With DLSS Frame Gen on, the in-between frames of each pair come back keyed by the two captures' timestamps, and `resolvePresentationTextures` shows the one nearest the displayed moment. Everything after that (shot detection, the artifact guard, scaling, presentation) is unchanged.
