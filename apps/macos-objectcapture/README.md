# Native Object Capture worker

Requires a Mac with a supported RealityKit Object Capture device, macOS 14+ and Xcode command line tools. The executable checks PhotogrammetrySession.isSupported at runtime.

```bash
cd apps/macos-objectcapture
swift build -c release
.build/release/scanmerge-objectcapture --check
.build/release/scanmerge-objectcapture /path/to/original-photos /path/to/machine.usdz full
```

Choose preview, medium, full or raw. Start with preview, then full and raw only when needed. The worker emits JSON lines with progress and warnings. It does not modify input photographs and publishes only a completed model. A minimum of 20 files is an implementation guard, not a reconstruction-quality recommendation. Take substantially more overlapping photographs.

Output coordinates are not assumed to be metric or aligned with ARKit. Use independent model and reference landmarks with the placement module. No automatic pose-to-model coordinate mapping or tag masking is claimed. Compilation and execution require macOS; Linux cannot validate RealityKit. The worker is not yet a Studio job.
