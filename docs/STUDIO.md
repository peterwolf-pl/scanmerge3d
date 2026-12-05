# Local reconstruction studio

Install from repository root:

```bash
python -m pip install -e '.[test,studio]'
python -m scanmerge3d.studio ~/ScanMergeWorkspace
```

Open http://127.0.0.1:8765 on the Mac. The service binds only to loopback. Copy independent complete captures to ~/ScanMergeWorkspace/captures and a verified marker registry to ~/ScanMergeWorkspace/measured-markers.json.

Select reference and moving sessions. The tool extracts AprilTags, triangulates marker corners, registers the sessions and exports two aligned colored point clouds with JSON diagnostics. Each job has a unique result directory. Original data is not changed. The UI provides file downloads after successful processing. Use an external PLY viewer for now.

This first studio does not provide in-browser 3D rendering, DXF editing, native phone transfer, global optimization, persistent job history in the UI or cancellation. Files remain on disk after process restart. A failed export may leave diagnostic outputs in its job folder. Only use trusted local capture folders.

## Multi-session network and persistent registry

The reference session and selected network sessions can be processed together. The optimizer rejects disconnected sessions and inconsistent loops; download network.json for diagnostics. Each successful cloud is exported into the same metric reference coordinate system. The first implementation caps each optimization at 100 sessions. No automatic dense fusion is performed.

The SQLite registry stores measured tag sizes and optional floor/room/XYZ/yaw metadata. One active record per tag ID is enforced within the workspace. The operator must ensure physical tags are not duplicated or moved after capture. If the registry has any entries, it replaces the previous JSON file as a source of measured marker sizes; populate all required IDs before processing. Positions are metadata only, not constraints. No surveyed positions are inferred from the CAD plan. Registry editing overwrites a record and does not yet retain history.
