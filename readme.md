# Shelf Health Scorer

A service that scores retail shelf health by downloading shelf images from AWS S3, sending them to an AI vision model via OpenRouter, and writing the computed scores back to a PostgreSQL database.

## How it works

1. Queries the database for rows where `health_score IS NULL`
2. Downloads each image from AWS S3
3. Resizes the image to max 640px (longest side) to reduce token usage
4. Sends the image to OpenRouter (default model: `google/gemini-3-flash-preview`) with a structured scoring prompt
5. Parses four scores from the model response: **Stock**, **Organization**, **Fronting**, **Facing**
6. Computes a weighted final score and writes it back to the database in batch transactions

### Scoring Weights

| Criterion    | Weight |
|--------------|--------|
| Stock Level  | 40%    |
| Organization | 20%    |
| Fronting     | 20%    |
| Facing       | 20%    |


## Requirements

- Go 1.21+
- PostgreSQL database
- AWS S3 bucket containing shelf images
- OpenRouter API key

## Setup

### 1. Clone and install dependencies

```bash
git clone <your-repo>
cd process-shelf-health
go mod tidy
```

### 2. Create a `.env` file

```env
# PostgreSQL
DB_HOST=your-db-host
DB_PORT=5432
DB_NAME=your-db-name
DB_USER=your-db-user
DB_PASSWORD=your-db-password

# AWS S3
AWS_ACCESS_KEY_ID=your-access-key
AWS_SECRET_ACCESS_KEY=your-secret-key
AWS_REGION=your-region

# OpenRouter
OPENROUTER_API_KEY=your-api-key
```

### 3. Run

```bash
go run process-shelf-health.go
```

Or build and run:

```bash
go build -o process-shelf-health
./process-shelf-health
```

## Output

Scored rows are updated in a single batch DB transaction per batch:

```
health_score = <computed weighted score>
updated_at   = <current UTC timestamp>
```

Example log output:

```
Total NULL rows: 12  |  Batch size: 4  |  Batches: 3
── Batch 1 | rows 1–4 ──────────────────────
[shelf_id=101] s3://my-bucket/images/shelf_101.jpg
      raw="8.5 7.0 9.0 8.0"  stock=8.5 org=7.0 fronting=9.0 facing=8.0 -> 8.35
      Batch DB update committed — 4 rows.
      Batch 1 done — 4 scored, 0 failed.
═══════════════════════════════════════════════
All batches complete — 12 scored, 0 failed.
```

---