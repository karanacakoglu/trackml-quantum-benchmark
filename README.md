# TrackML 10-3d and ColliderML replication

Read the [analysis plan and preregistration, version 1.1](PREREGISTRATION.md) for the hypotheses, comparisons, decision rules and timeline. The document is dated 26 December 2026. The repository records the publication history separately.

- **TrackML (Part A)** is exploratory. The plan documents what was known during training. The [output-free r2 notebook](trackml_asama10_3d_geometri.ipynb) contains the original training and analysis code.
- **ColliderML (Part B)** specifies a separate replication. The protocol calls for publishing event lists and graph choices before training and a separate manifest before test scoring.

## Verify this snapshot

Run the following from this directory using Python 3 and the GNU checksum utility.

```sh
sha256sum -c SHA256SUMS
python3 -B generators/make_nb10_3d.py regenerated
cmp trackml_asama10_3d_geometri.ipynb regenerated/trackml_asama10_3d_geometri.ipynb
```

The generator rebuilds the notebook without running any training or evaluation. Use LF line endings for byte comparisons. SHA256SUMS covers the files in this snapshot. The training and analysis digests in section A8 cover selected source strings assembled by the generator.

## Scope

Running the notebook requires the project modules, data, manifests and Stage 10-3b reference artifacts described in the notebook. This snapshot excludes those inputs, run records, model weights, scores and internal research notes. The additional patience analysis in section A6 and the Part B implementation are separate from the archived notebook.
