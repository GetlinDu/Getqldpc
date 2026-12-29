# Release notes

[Home](../README.md) · [Study history](studies/README.md)

## v1.3.0

This release reorganizes the research workflow. It preserves the numerical kernels, control parameters and published measurements from v1.2.0.

| Previous usage | Current behavior |
|---|---|
| Run `getqldpc` without an output directory | A unique directory is allocated under `runs/`. Use the printed path when referring to a new run. |
| Reuse an output name | Choose another directory or explicitly pass `--overwrite` for unpublished files. The public experiment commands protect the checkout's `results/` directory. |
| `getqldpc --refined` | Still runs joint search and adds Refined. Use `getqldpc --decoder refined` for a fixed projective baseline without search. |
| `getqldpc-ablation replay --output-dir SOURCE` | Still accepted. Prefer `--input-dir SOURCE`. |
| Redraw published plots in place | `getqldpc-ablation plot --input-dir SOURCE` draws into a new run. Optional `--output-dir DEST` selects another directory. |
| Read an archived report | The [archive module](development.md#research-archives) reads both unversioned reports and new version-1 reports. Historical data needs no migration. |
| Use a decoder-specific factory or a native decoding method | Existing imports and return types remain available. [New helpers](api.md) expose presets and prediction-only results. |
| Find a version comparison on the project homepage | Use the [study index](studies/README.md) for protocols and the [demo catalog](../demos/README.md) for runnable examples. |

For previous versions, the study index links each frozen source revision to its measurements. The repository has no independent v0.1.1 revision. Repeating the original timing comparison requires a trusted copy of that version.
