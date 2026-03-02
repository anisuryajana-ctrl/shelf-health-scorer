package main

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/jpeg"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"log"
	"math"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/s3"
	"github.com/joho/godotenv"
	_ "github.com/lib/pq"
	"golang.org/x/image/draw"
)

// ── Config ────────────────────────────────────────────────────────────────────

var (
	dbHost     = os.Getenv("DB_HOST")
	dbPort     = getEnvOrDefault("DB_PORT", "5432")
	dbName     = os.Getenv("DB_NAME")
	dbUser     = os.Getenv("DB_USER")
	dbPassword = os.Getenv("DB_PASSWORD")

	awsAccessKey    = os.Getenv("AWS_ACCESS_KEY_ID")
	awsSecretKey    = os.Getenv("AWS_SECRET_ACCESS_KEY")
	awsRegion       = getEnvOrDefault("AWS_REGION", "ap-south-1")
	openrouterKey   = os.Getenv("OPENROUTER_API_KEY")

	table         = "sapien_vision.shelf_health_data"
	model         = getEnvOrDefault("SCORER_MODEL", "google/gemini-3-flash-preview")
	batchSize     = getEnvInt("BATCH_SIZE", 4)
	imageMaxSize  = getEnvInt("IMAGE_MAX_SIZE", 640)
	timeoutS      = getEnvInt("TIMEOUT_S", 180)

	openrouterURL = "https://openrouter.ai/api/v1/chat/completions"
)

var weights = map[string]float64{
	"stock":    0.4,
	"org":      0.2,
	"fronting": 0.2,
	"facing":   0.2,
}
var keys = []string{"stock", "org", "fronting", "facing"}

const prompt = `You are evaluating the health of a retail store shelf from a single image.

Return ONLY the four criterion scores (each 0.0 to 10.0, one decimal place).

Criteria (order is fixed):
1) Stock Level: Evaluates how well stocked the shelf is.
Reduce the score when empty gaps, low stock, or missing products are visible.
2) Organization: Reduce the score if products are mixed incorrectly or disorganized or misplaced or tilted.
3) Fronting: Fronting is satisfied when items are positioned at the front edge of the shelf facing outward.
Do NOT consider empty gaps here - only front alignment.
4) Facing: All primary brand faces (logos and front labels) must be clearly visible and facing outward.
Do NOT penalize this metric for low stock or fronting issues.
Focus only on whether visible products show their front labels clearly.

OUTPUT FORMAT (STRICT):
Return ONLY four numbers separated by single spaces in this exact order:
Stock Organization Fronting Facing

Rules:
- Use one decimal place for each number.
- Output ONLY the four numbers (no extra text, no JSON, no punctuation, no markdown).
Again this is a strict instruction to output only the four scores or numbers separated by spaces, nothing else. No explanations, no labels, no formatting, just the four scores in order.`

// ── Helpers ───────────────────────────────────────────────────────────────────

// Fetching the string environment variables with default values
func getEnvOrDefault(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

// Fetching the integer environment variables 
func getEnvInt(key string, def int) int {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}

func getDB() (*sql.DB, error) {
	dsn := fmt.Sprintf("host=%s port=%s dbname=%s user=%s password=%s sslmode=require",
		dbHost, dbPort, dbName, dbUser, dbPassword)
	return sql.Open("postgres", dsn)
}

// ── DB helpers ────────────────────────────────────────────────────────────────

type Row struct {
	ShelfID     int
	EvidenceURL string
}

type ScoredRow struct {
	ShelfID     int
	HealthScore float64
}

func countPending(db *sql.DB) (int, error) {
	var count int
	err := db.QueryRow(fmt.Sprintf(`
		SELECT COUNT(*) FROM %s
		WHERE health_score IS NULL
		  AND evidence_url IS NOT NULL
		  AND deleted_at IS NULL
	`, table)).Scan(&count)
	return count, err
}

func fetchBatch(db *sql.DB, limit, offset int) ([]Row, error) {
	rows, err := db.Query(fmt.Sprintf(`
		SELECT shelf_id, evidence_url
		FROM %s
		WHERE health_score IS NULL
		  AND evidence_url IS NOT NULL
		  AND deleted_at IS NULL
		ORDER BY shelf_id ASC
		LIMIT $1 OFFSET $2
	`, table), limit, offset)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var batch []Row
	for rows.Next() {
		var r Row
		if err := rows.Scan(&r.ShelfID, &r.EvidenceURL); err != nil {
			return nil, err
		}
		batch = append(batch, r)
	}
	return batch, rows.Err()
}

func batchUpdateScores(db *sql.DB, scored []ScoredRow) error {
	tx, err := db.Begin()
	if err != nil {
		return err
	}

	stmt, err := tx.Prepare(fmt.Sprintf(`
		UPDATE %s
		SET health_score = $1,
		    updated_at   = $2
		WHERE shelf_id = $3
	`, table))
	if err != nil {
		tx.Rollback()
		return err
	}
	defer stmt.Close()

	now := time.Now().UTC()
	for _, r := range scored {
		if _, err := stmt.Exec(r.HealthScore, now, r.ShelfID); err != nil {
			tx.Rollback()
			return fmt.Errorf("update shelf_id=%d: %w", r.ShelfID, err)
		}
	}

	if err := tx.Commit(); err != nil {
		tx.Rollback()
		return err
	}
	log.Printf("      Batch DB update committed — %d rows.", len(scored))
	return nil
}

// ── S3 download ───────────────────────────────────────────────────────────────

func downloadFromS3(ctx context.Context, s3URL string) ([]byte, error) {
	parsed, err := url.Parse(s3URL)
	if err != nil {
		return nil, err
	}
	bucket := parsed.Host
	key := strings.TrimPrefix(parsed.Path, "/")

	cfg, err := config.LoadDefaultConfig(ctx,
		config.WithRegion(awsRegion),
		config.WithCredentialsProvider(credentials.NewStaticCredentialsProvider(
			awsAccessKey, awsSecretKey, "",
		)),
	)
	if err != nil {
		return nil, err
	}

	client := s3.NewFromConfig(cfg)
	resp, err := client.GetObject(ctx, &s3.GetObjectInput{
		Bucket: aws.String(bucket),
		Key:    aws.String(key),
	})
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	return io.ReadAll(resp.Body)
}

// ── Image resize ──────────────────────────────────────────────────────────────

func resizeImage(imgBytes []byte) ([]byte, error) {
	src, _, err := image.Decode(bytes.NewReader(imgBytes))
	if err != nil {
		return nil, err
	}

	bounds := src.Bounds()
	w, h := bounds.Dx(), bounds.Dy()

	// Scale down so longest side = imageMaxSize, never upscale
	if w > imageMaxSize || h > imageMaxSize {
		if w > h {
			h = h * imageMaxSize / w
			w = imageMaxSize
		} else {
			w = w * imageMaxSize / h
			h = imageMaxSize
		}
	}

	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.BiLinear.Scale(dst, dst.Bounds(), src, src.Bounds(), draw.Over, nil)

	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, dst, &jpeg.Options{Quality: 90}); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func toDataURL(imgBytes []byte) string {
	return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(imgBytes)
}

// ── Score parser ──────────────────────────────────────────────────────────────

var numRE = regexp.MustCompile(`\b(10(?:\.0+)?|[0-9](?:\.\d+)?)\b`)

func clamp(v float64) float64 {
	return math.Round(math.Max(0, math.Min(10, v))*10) / 10
}

func parseFourScores(raw string) (map[string]float64, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, fmt.Errorf("empty response from model")
	}

	// Clean noise
	cleaned := regexp.MustCompile("```[a-zA-Z]*").ReplaceAllString(raw, "")
	cleaned = regexp.MustCompile(`[\"'` + "`" + `\[\]{}()\|\\]`).ReplaceAllString(cleaned, " ")
	cleaned = regexp.MustCompile(`[A-Za-z_]+\s*[:=)\d]*`).ReplaceAllString(cleaned, " ")
	cleaned = strings.Join(strings.Fields(cleaned), " ")

	matches := numRE.FindAllString(cleaned, -1)
	if len(matches) < 4 {
		// fallback: try raw string
		matches = numRE.FindAllString(raw, -1)
	}
	if len(matches) < 4 {
		return nil, fmt.Errorf("could not parse 4 scores from: %.200q", raw)
	}

	result := make(map[string]float64)
	for i, k := range keys {
		v, _ := strconv.ParseFloat(matches[i], 64)
		result[k] = clamp(v)
	}
	return result, nil
}

func computeScore(metrics map[string]float64) float64 {
	var score float64
	for k, w := range weights {
		score += w * metrics[k]
	}
	return math.Round(score*10) / 10
}

// ── OpenRouter call ───────────────────────────────────────────────────────────

type orMessage struct {
	Role    string        `json:"role"`
	Content []interface{} `json:"content"`
}

type orPayload struct {
	Model       string      `json:"model"`
	Messages    []orMessage `json:"messages"`
	Temperature float64     `json:"temperature"`
	TopP        float64     `json:"top_p"`
	MaxTokens   int         `json:"max_tokens"`
}

type orResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
}

func scoreImageOpenRouter(ctx context.Context, client *http.Client, imgBytes []byte) (float64, error) {
	payload := orPayload{
		Model: model,
		Messages: []orMessage{{
			Role: "user",
			Content: []interface{}{
				map[string]string{"type": "text", "text": prompt},
				map[string]interface{}{
					"type":      "image_url",
					"image_url": map[string]string{"url": toDataURL(imgBytes)},
				},
			},
		}},
		Temperature: 0,
		TopP:        1,
		MaxTokens:   60,
	}

	body, _ := json.Marshal(payload)
	req, err := http.NewRequestWithContext(ctx, "POST", openrouterURL, bytes.NewReader(body))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Authorization", "Bearer "+openrouterKey)
	req.Header.Set("Content-Type", "application/json")

	resp, err := client.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()

	respBytes, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 200 {
		return 0, fmt.Errorf("OpenRouter error [%d]: %.500s", resp.StatusCode, respBytes)
	}

	var orResp orResponse
	if err := json.Unmarshal(respBytes, &orResp); err != nil {
		return 0, err
	}
	if len(orResp.Choices) == 0 {
		return 0, fmt.Errorf("no choices in response")
	}

	raw := strings.TrimSpace(orResp.Choices[0].Message.Content)
	metrics, err := parseFourScores(raw)
	if err != nil {
		return 0, err
	}

	score := computeScore(metrics)
	log.Printf("      raw=%q  stock=%.1f org=%.1f fronting=%.1f facing=%.1f -> %.2f",
		raw, metrics["stock"], metrics["org"], metrics["fronting"], metrics["facing"], score)
	return score, nil
}

// ── Per-row worker ────────────────────────────────────────────────────────────

func processRow(ctx context.Context, httpClient *http.Client, row Row) (*ScoredRow, error) {
	log.Printf("[shelf_id=%d] %s", row.ShelfID, row.EvidenceURL)

	rawBytes, err := downloadFromS3(ctx, row.EvidenceURL)
	if err != nil {
		return nil, fmt.Errorf("s3 download: %w", err)
	}

	imgBytes, err := resizeImage(rawBytes)
	if err != nil {
		return nil, fmt.Errorf("resize: %w", err)
	}

	score, err := scoreImageOpenRouter(ctx, httpClient, imgBytes)
	if err != nil {
		return nil, fmt.Errorf("scoring: %w", err)
	}

	return &ScoredRow{ShelfID: row.ShelfID, HealthScore: score}, nil
}

// ── Main ──────────────────────────────────────────────────────────────────────

func main() {
	godotenv.Load()
	dbHost = os.Getenv("DB_HOST")
	dbName = os.Getenv("DB_NAME")
	dbUser = os.Getenv("DB_USER")
	dbPassword = os.Getenv("DB_PASSWORD")
	dbPort = getEnvOrDefault("DB_PORT", "5432")
	awsAccessKey = os.Getenv("AWS_ACCESS_KEY_ID")
	awsSecretKey = os.Getenv("AWS_SECRET_ACCESS_KEY")
	awsRegion = getEnvOrDefault("AWS_REGION", "ap-south-1")
	openrouterKey = os.Getenv("OPENROUTER_API_KEY")
	model = getEnvOrDefault("SCORER_MODEL", "google/gemini-3-flash-preview")
	batchSize = getEnvInt("BATCH_SIZE", 4)
	imageMaxSize = getEnvInt("IMAGE_MAX_SIZE", 640)
	timeoutS = getEnvInt("TIMEOUT_S", 180)

	db, err := getDB()
	if err != nil {
		log.Fatalf("DB connection failed: %v", err)
	}
	defer db.Close()

	if err := db.Ping(); err != nil {
		log.Fatalf("DB ping failed: %v", err)
	}

	total, err := countPending(db)
	if err != nil {
		log.Fatalf("count_pending failed: %v", err)
	}
	if total == 0 {
		log.Println("No NULL health_score rows found. Nothing to do.")
		return
	}

	batches := (total + batchSize - 1) / batchSize
	log.Printf("Total NULL rows: %d  |  Batch size: %d  |  Batches: %d", total, batchSize, batches)

	httpClient := &http.Client{Timeout: time.Duration(timeoutS) * time.Second}
	ctx := context.Background()

	totalOK, totalFail := 0, 0
	offset := 0
	batchNum := 0

	for {
		rows, err := fetchBatch(db, batchSize, offset)
		if err != nil {
			log.Fatalf("fetchBatch failed: %v", err)
		}
		if len(rows) == 0 {
			break
		}

		batchNum++
		log.Printf("── Batch %d | rows %d–%d ──────────────────────",
			batchNum, offset+1, offset+len(rows))

		// Score all rows in this batch concurrently
		var mu sync.Mutex
		var wg sync.WaitGroup
		sem := make(chan struct{}, batchSize)
		var scored []ScoredRow
		failed := 0

		for _, row := range rows {
			wg.Add(1)
			sem <- struct{}{}
			go func(r Row) {
				defer wg.Done()
				defer func() { <-sem }()

				result, err := processRow(ctx, httpClient, r)
				mu.Lock()
				defer mu.Unlock()
				if err != nil {
					log.Printf("      FAILED [shelf_id=%d]: %v", r.ShelfID, err)
					failed++
				} else {
					scored = append(scored, *result)
				}
			}(row)
		}
		wg.Wait()

		if len(scored) > 0 {
			if err := batchUpdateScores(db, scored); err != nil {
				log.Printf("      batchUpdateScores error: %v", err)
			}
		}

		totalOK += len(scored)
		totalFail += failed
		log.Printf("      Batch %d done — %d scored, %d failed.", batchNum, len(scored), failed)

		offset += failed
	}

	log.Println("═══════════════════════════════════════════════")
	log.Printf("All batches complete — %d scored, %d failed.", totalOK, totalFail)
	log.Println("═══════════════════════════════════════════════")
}