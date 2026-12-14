# metal2vulkan in pearOS

This is a fork of [steelbrain/metal2vulkan](https://github.com/steelbrain/metal2vulkan) (dual licence GPL-2.0-or-later OR LGPL-3.0-or-later).

**Licence of this fork (decision of the pearOS owner, 2026-11-22):** the pearOS changes are a derivative work and are released under **GPL-2.0-or-later**, with the source open in this repository.  The upstream code keeps its own
licence notice (the files carry the upstream SPDX line); the text of the licence is in `LICENSE-GPL-2.0`.  This repository is the only place in pearOS where GPL code lives: the BSD-2-Clause repositories (`Metal`, `darwinator`, `WindowServer` ...)
do **not** contain it and do not link it.  It reaches them through a process boundary: a helper program (the Vulkan helper of the `Metal` plan) that speaks to `PearMetalDriver` over a socket.

What pearOS needs from it, in order:
1. `crates/metal2vulkan-air`: reads the `.metallib` / AIR bitcode that Apple's frameworks (RenderBox, QuartzCore, CoreImage) ship.
2. `crates/metal2vulkan`: compiles the AIR into SPIR-V / Vulkan pipelines.
3. `crates/metal2vulkan-runtime`: command queues, encoders, buffers, textures on a Vulkan device (lavapipe in the VM, a real GPU later).
What is added here: the helper process (a C ABI / socket front for `PearMetalDriver`), IOSurface-backed textures, a FreeBSD build.  Changes go on the `pearos` branch and are kept small and mergeable upstream.

Apple files are never committed here: the metallibs come from the owner's Mac at run time.

`newLibraryWithSource:` (the helper's `LIBRARY_SOURCE` request) runs `pear-msl`, built from pearOS-bsd/Metal `compiler/` and installed beside the helper (`PEAR_MSL` names another path).  It is a separate process: LLVM is not linked into this program.  See Metal `docs/MSL.md`.
