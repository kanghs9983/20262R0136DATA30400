# Inference assets

[Manifest](manifest.csv) lists file sizes, SHA-256, roles and distribution.
[Development inventory](upstream_inventory.csv) identifies the archived inputs to the export. Those historic paths describe provenance, not dependencies of the portable replay.

* `bash run.sh final` uses only official_mean.npz and the two original JSON inputs.
* `bash run.sh inference` reconstructs competition from all 300 scores per query, protects reference slots and recomputes both corrections from the three channel similarities. It does not open official_mean.npz.
* `bash run.sh inference --features cache/mean_inference.npz` runs both trained heads on private embeddings instead of loading channel_scores.npz.
* `bash run.sh train --features cache/mean_train.npz` fits the two CPU heads only, using private embeddings. Use a fresh output directory. Never publish the private files or the competition inputs.

For the last two commands install requirements-leaf.txt in a separate environment. Both private files use numerical arrays only. The two seller adapters are used when encoding text, not when reusing embeddings.

The encrypted head inputs are distributed via [GitHub Releases](https://github.com/kanghs9983/20262R0136DATA30400/releases/tag/leaf384-features). See [the restoration instructions](../README.md#download-the-optional-head-training-and-checkpoint-inputs) before using the two optional commands.
