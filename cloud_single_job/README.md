# 23andMe v5 ancestry classifier on Cloud Run

One execution stages the bucket inputs, runs steps 1–7 in order, trains and evaluates the classifier, and applies it to the matched build-37 v5 files. Cloud Build assembles the image. All data processing runs inside one Cloud Run job with one task. All project code is in this folder. The Docker build installs third-party dependencies.

## Start from Google Cloud Shell

Clone the repository in Cloud Shell and change into `cloud_single_job/`. In config.json, replace every occurrence of `your-ref-bucket` with the reference bucket name and `your-data-bucket` with the participant and output bucket name. Keep the rest of each object path. Then supply your project ID, runtime service account email, and Artifact Registry Docker repository in Cloud Shell.

~~~bash
git clone https://github.com/lorenasandoval88/ancestry_classification_for_v5_23andme_files.git
cd ancestry_classification_for_v5_23andme_files/cloud_single_job
nano config.json
export PROJECT_ID='project-name'
export RUNTIME_SA='service-account'
export REPO='your-registry-repository'
bash deploy.sh
~~~

The script builds the image, deploys the job, and starts a billable execution. It returns after the execution starts. The script uses the project and service account you specify. It uses the Docker repository supplied in REPO and defaults to region `us-east4`. You can override REGION or JOB_NAME. The new job name is `my23-v5-ancestry-single-job`. The default output prefix is `gs://your-data-bucket/ancestry/my23_v5_ancestry_model_single_job`. A job execution uses 8 vCPU, 32 GiB, a 24-hour timeout, and zero automatic retries. The region must have capacity/quota for this size. Only files listed in source_files.txt enter the build.

The package assumes the existing project has the Cloud Build, Artifact Registry and Cloud Run APIs enabled, a regional Docker repository, and the runtime account described above. The deployer needs permission to submit builds, deploy/execute the job and act as that runtime account. The build identity must be able to read build inputs and push the image. The runtime identity needs object read access on both input buckets and object read/create access under the output prefix. For a different output bucket, grant it the corresponding access there. Use an access-controlled output location because the job writes raw-file copies, a participant catalog, and individual predictions. The script leaves IAM setup to the project administrator.

## Inputs and outputs

config.json contains the full GCS URIs and expected counts from the original run. Edit it before building if objects moved. The job expects the same manifest content and original reference split. Switching genome builds, chip versions or manifest content requires a compatible coordinate table and corresponding source changes.

| Input | Location or config field |
|---|---|
| Phase 3 GRCh37 reference | gs://your-ref-bucket/phase3/ (22 chromosome VCFs plus .tbi indexes) |
| Original v5 JSON manifest | gs://your-ref-bucket/ancestry/1_prepared_data/input/v5_manifest.json |
| Training and test memberships | train2003.txt and test501.txt beside the manifest. baseline_split points to independently stored .keep lists. |
| Population labels and kinship | sources.panel and sources.kinship |
| Personal genotype text files | gs://your-data-bucket/geneticFiles/ (stored object names from the two metadata files) |
| Eligible files and participant mapping | sources.chip_report and sources.participants |
| Output root | output_root in config.json |

The archived batch has 885 participant records, 1,018 file records and 74 eligible files. If the index files have changed, review the matching batch and edit the three expected counts together where appropriate. The raw genotype prefix in the chip and participant indexes must be geneticFiles/. The original 2,003/501 reference split stays fixed. A fresh run fails on a missing input, mismatched membership, or changed manifest; it does not fall back to an earlier model.

Look under each numbered folder for source/RUN_ID, input/RUN_ID and results/RUN_ID. This folder uses source/ without a historical run ID; the job adds the new execution ID in Cloud Storage. The manuscript appendix gives the file-by-file inventory.

| Stage | Principal files produced under results/RUN_ID |
|---|---|
| 1. Prepare | chromosomes/chrN/chrN.pgen, chrN.pvar.zst, chrN.psam, variant_map.tsv.gz and summary.json; reports/prepare_summary.json |
| 2. Split | train2003.keep, test501.keep, split_summary.json |
| 3. Audit | population_counts.tsv, broad_group_counts.tsv, all_close_pairs.tsv, cross_split_pairs.tsv, related_test_ids.txt, train2003_cv_groups.tsv, audit_summary.json |
| 4. QC and LD pruning | selected_markers.txt, qc_removed.txt, ld_pruned_out.txt and PLINK logs per chromosome; marker_summary.json |
| 5. Fit | model.joblib, selected_markers.tsv, cv_scores.json, training_summary.json, model_checksums.json |
| 6. Test and export | test_summary.json, predictions.tsv, confusion_matrix.tsv, by_actual_group.tsv, by_population.tsv, onnx_parity.json, browser/{model.onnx,markers.json,metadata.json} |
| 7. Apply | summary.json, predictions.json, individuals/, consolidated_participants.json, v5_build37_table.csv, merge_audit.json and browser/ |

Every step publishes _SUCCESS.json last. The 501 reference test people have known panel labels. The application files yield predictions against five reference groups. Those probabilities do not quantify ancestry fractions.

## Monitor, read results and resume

The execution name printed by gcloud is the default RUN_ID. The first job log message also reports it. With the defaults:

~~~bash
PROJECT="$PROJECT_ID"
REGION=us-east4
JOB=my23-v5-ancestry-single-job
ROOT="$(python3 -c 'import json; print(json.load(open("config.json"))["output_root"].rstrip("/"))')"
gcloud run jobs executions list --job="$JOB" --project="$PROJECT" --region="$REGION"
gcloud run jobs logs read "$JOB" --project="$PROJECT" --region="$REGION" --limit=60
RUN_ID='paste-the-execution-name-here'
gcloud run jobs executions describe "$RUN_ID" --project="$PROJECT" --region="$REGION"
gcloud storage cat "$ROOT/6_test_model/results/$RUN_ID/test_summary.json"
gcloud storage cat "$ROOT/7_apply_v5_classifier/results/$RUN_ID/summary.json"
gcloud storage ls "$ROOT/7_apply_v5_classifier/results/$RUN_ID/_SUCCESS.json"
~~~

After a failed or timed-out execution has stopped, use the same deployed image and original RUN_ID to verify and reuse completed checkpoints. Launch only one execution for a given RUN_ID at a time. Model fitting restarts if it stopped before its artifact bundle was published. Source, input, or configuration changes require a fresh run ID.

~~~bash
gcloud run jobs execute "$JOB" --project="$PROJECT" --region="$REGION" \
  --update-env-vars="RUN_ID=$RUN_ID" --async
~~~

For a fresh rebuild using the deployed image and its configuration, execute the job without the RUN_ID override. For an offline preview in this directory, use `python3 pipeline.py --dry-run`. Docker build checks include manifest integrity, stage dispatch, synthetic Python/ONNX parity, PLINK/bcftools processing, and the browser parser. A live run in your project is needed to verify current bucket access and full-scale results.

## Source

Adapted from Lorena Sandoval's MIT-licensed [cloud pipeline](https://github.com/lorenasandoval88/ancestry_classification_for_v5_23andme_files/tree/26dc1410ab5d1ef59a7c6b5e948da09da2ea8d08/cloud), historical run my23-20261028-154934. Runtime staging, one-command execution and per-run raw-file snapshots are packaging changes. The repository's updated ONNX export includes PCA coordinates. Historical PCA reference tables under runs/RUN_ID/pca_reference/ were a separate export and are outside the seven-stage job. The source archive and the Word manuscript exclude individual genotype and participant records.
