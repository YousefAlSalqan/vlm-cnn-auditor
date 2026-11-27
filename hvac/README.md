# Standalone HVAC pipe-insulation review

Run from the checkout root with Python 3.11 or 3.12, FFmpeg/FFprobe on PATH and a dedicated PostgreSQL database. Keep the virtual environment, data root, credentials, checkpoints and exports outside Git. The app binds to loopback and runs without public sharing.

```bash
python -m venv /path/outside/git/hvac-venv
source /path/outside/git/hvac-venv/bin/activate
python -m pip install -r hvac/requirements.txt
export HVAC_DATA_ROOT=/path/outside/git/private-hvac-data
# Set HVAC_DATABASE_URL using your approved secret configuration.
# Optional: set HVAC_RESEARCH_DATABASE_URL for a separate reference database.
python -m hvac --init-db
python -m hvac --fake-models
```

Open http://127.0.0.1:7861. **Fake-model mode** produces synthetic proposals for software verification. Its outputs do not measure detector performance. `--init-db` initializes or upgrades the isolated `hvac` schema and seeds the pipe-insulation references. The research schema uses the separate database URL when configured.

Upload one still photo or an MP4/MOV video. Select a frame and compare the **YOLO**, **SAM 3** and **Combined** tabs. Check the SAM 3 candidates you want to keep, choose their defect class, and click **Approve labels**. The local app records the approval as `local-review`. Use **Draw a label** to draft and add a polygon, or **Edit labels as JSON** to change existing labels and edit polygons. An optional `"confirmed_detection":"d0"` on an approved candidate records the reviewer's confirmation that the eligible YOLO box depicts the same defect on the same pipe. Use **Reject suggestions** to record a rejection without creating a training case, **No defect** to create an explicitly negative case, or **Unassessable** to exclude a frame. Reject suggestions and Unassessable withdraw any previous approval for that frame. Matching details are under **Machine evidence**.

PostgreSQL owns the latest approval. The Combined view, **See JSON**, and its download share one saved revision. Download URLs stay pinned to the revision displayed when they were issued. Use **Combine** for the selected preview and **Combine All** for all proposals. Both show grouped machine labels and preview JSON. The **Raw image**, **YOLO**, and **SAM 3** tabs show the corresponding full frame.

Each inference saves JSONB in `hvac.yolo_results`, `hvac.sam3_results`, and `hvac.comparison_results`. The rows share the frame key, and new rows carry their recording time. The original frame columns remain available to existing readers. Approvals and their history live in `hvac.approved_hvac_frame_annotations` and `hvac.review_events`.

Every media analysis loads the current pipe-insulation phrases from `research.pipe_insulation` and records the exact phrases and source records in the SAM 3 result. The table includes the installation guide and VIP paper.

Training ZIPs read one database snapshot and contain approved cases, including explicit no-defect examples. Evidence ZIPs also include source media, machine results, overlays and review history. Keep media and exports private.

## Real checkpoints

The earlier pilot used the [public VIP YOLO11m split-1 artifact](https://wandb.ai/auth_cvml/VIP-Damage_Detection/runs/ezxse4h6), `best.pt`, with SHA-256 `6582ed2545e7a78fc8d551ac43ed25ab2d3d6f9bca1e545d214d9457e4f4f9ba` and class map `0: hole, 1: open_insulation`. The adapter verifies both identifiers. Confirm product-use rights and verify access before acquiring it. Performance on foam pipe insulation remains unverified.

Install a device-compatible PyTorch build, Ultralytics and a Transformers release that exposes `Sam3Model` and `Sam3Processor` in the HVAC environment. The Windows CPU smoke test used PyTorch 2.15.0+cpu, Ultralytics 8.4.215 and Transformers 5.8.1. Obtain approved access to [facebook/sam3](https://huggingface.co/facebook/sam3), configure Hugging Face authentication using the approved secret mechanism, and choose a full checkpoint revision SHA. GPU memory requirements still need verification.

```bash
python -m hvac --yolo-weights /private/weights/best.pt --sam-revision FULL_COMMIT_SHA --device cuda:0
```

Both adapters process the same canonical RGB pixels sequentially. Video source frame indices use stride five and timestamps come from the selected decoder frames' presentation timestamps. Video intake accepts at most 720 samples and a coded long edge of at most 1920 pixels. Supported photos are JPG, PNG and WebP up to 16 megapixels. Retry failed processing by analyzing the media as a new session. Earlier machine evidence stays available.

## Verification

```bash
# Use a disposable HVAC database to enable the PostgreSQL integration tests.
python -m unittest -v hvac.test_hvac
```

Use `HVAC_TEST_DATABASE_URL` for the disposable database. With no test database, PostgreSQL integration cases are skipped. Real video inference performance, held-out accuracy, and independent durable hosting require separate validation.
