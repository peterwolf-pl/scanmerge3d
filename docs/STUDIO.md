# Local reconstruction studio

Install from repository root:

```bash
python -m pip install -e '.[test,studio]'
python -m scanmerge3d.studio ~/ScanMergeWorkspace
```

Open http://127.0.0.1:8765 on the Mac. The service binds only to loopback. Copy independent complete captures to ~/ScanMergeWorkspace/captures and a verified marker registry to ~/ScanMergeWorkspace/measured-markers.json.

Select reference and moving sessions. The tool extracts AprilTags, triangulates marker corners, registers the sessions and exports two aligned colored point clouds with JSON diagnostics. Each job has a unique result directory. Original data is not changed. The UI provides file downloads after successful processing. Use an external PLY viewer for now.

This first studio does not provide in-browser 3D rendering, DXF editing, native phone transfer, global optimization, persistent job history in the UI or cancellation. Files remain on disk after process restart. A failed export may leave diagnostic outputs in its job folder. Only use trusted local capture folders.
