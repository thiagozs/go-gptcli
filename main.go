package main

import (
	"bufio"
	"context"
	"crypto/rand"
	"encoding/base64"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"os/user"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"

	openai "github.com/openai/openai-go/v2"
	"github.com/openai/openai-go/v2/option"
	"github.com/openai/openai-go/v2/shared"
	yaml "gopkg.in/yaml.v3"
)

// ===================== Config & Profiles =====================

type Profile struct {
	Model     string   `yaml:"model"`
	System    string   `yaml:"system"`
	Temp      *float64 `yaml:"temp"` // ausente ou < 0 omite o campo (alguns modelos só aceitam o padrão)
	BaseURL   string   `yaml:"base_url"`
	Proxy     string   `yaml:"proxy"`
	Format    string   `yaml:"format"`     // text|markdown|json
	MaxTokens int      `yaml:"max_tokens"` // 0 = omitido
}

type Config struct {
	APIKey   string             `yaml:"api_key"`
	Default  string             `yaml:"default"`
	Profiles map[string]Profile `yaml:"profiles"`
}

func configDir() string {
	usr, err := user.Current()
	if err != nil {
		return "."
	}
	return filepath.Join(usr.HomeDir, ".config", "gptcli")
}

func configPath() string { return filepath.Join(configDir(), "config.yaml") }

func loadConfig() (*Config, error) {
	b, err := os.ReadFile(configPath())
	if err != nil {
		if os.IsNotExist(err) {
			return &Config{Profiles: map[string]Profile{}}, nil
		}
		return nil, err
	}
	var cfg Config
	if err := yaml.Unmarshal(b, &cfg); err != nil {
		return nil, err
	}
	if cfg.Profiles == nil {
		cfg.Profiles = map[string]Profile{}
	}
	return &cfg, nil
}

// ===================== Flags =====================

type Flags struct {
	APIKey       string
	Model        string
	System       string
	Temp         float64
	BaseURL      string
	Proxy        string
	Format       string
	Profile      string
	JSON         bool
	NoContext    bool
	MaxTokens    int64
	Repl         bool
	Image        bool
	ImageModel   string
	ImageSize    string
	ImageQuality string
	ImageFormat  string
	ImageOut     string
	ImageCount   int
	TTS          bool
	TTSModel     string
	TTSVoice     string
	TTSFormat    string
	TTSLanguage  string
	TTSOut       string
}

func parseFlags() *Flags {
	f := &Flags{}
	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "\nUso: %s [flags] [prompt]\n\n", os.Args[0])
		fmt.Fprintln(os.Stderr, "Se não houver prompt nem stdin, use --repl para o modo interativo.")
		fmt.Fprintln(os.Stderr, "Use --image para gerar imagens a partir do prompt.")
		fmt.Fprintln(os.Stderr, "\nFlags:")
		flag.PrintDefaults()
	}
	flag.StringVar(&f.APIKey, "api-key", "", "OpenAI API key (ou use OPENAI_API_KEY)")
	flag.StringVar(&f.Model, "model", "gpt-6.1-terra", "modelo (ex: gpt-6.1-terra, gpt-6-luna, gpt-4.1)")
	flag.StringVar(&f.System, "system", "", "mensagem de sistema")
	// -1 => não enviar 'temperature' (usa o default do modelo)
	flag.Float64Var(&f.Temp, "temp", -1, "temperature (0-2). Omitido = default do modelo")
	flag.StringVar(&f.BaseURL, "base-url", "", "Base URL customizada (opcional)")
	flag.StringVar(&f.Proxy, "proxy", "", "HTTP(S) proxy (ex: http://user:pass@host:port)")
	flag.StringVar(&f.Format, "format", "text", "formato de saída: text|markdown|json")
	flag.StringVar(&f.Profile, "profile", "", "nome do profile do config.yaml")
	flag.BoolVar(&f.JSON, "json", false, "atalho para --format json")
	flag.BoolVar(&f.NoContext, "no-context", false, "não manter histórico na sessão (turno único)")
	flag.Int64Var(&f.MaxTokens, "max-tokens", 0, "limite de tokens da resposta (0 = auto)")
	flag.BoolVar(&f.Repl, "repl", false, "entra no modo interativo (REPL)")
	flag.BoolVar(&f.Image, "image", false, "gera imagem em vez de texto")
	flag.StringVar(&f.ImageModel, "image-model", "gpt-image-1", "modelo de imagem (ex: gpt-image-1, dall-e-3)")
	flag.StringVar(&f.ImageSize, "image-size", "", "tamanho da imagem (ex: 1024x1024)")
	flag.StringVar(&f.ImageQuality, "image-quality", "", "qualidade da imagem (auto|high|medium|low|hd etc)")
	flag.StringVar(&f.ImageFormat, "image-format", "", "formato para gpt-image-1 (png|jpeg|webp)")
	flag.StringVar(&f.ImageOut, "image-out", "", "arquivo ou diretório destino (default: ./gpt-image-<timestamp>.png)")
	flag.IntVar(&f.ImageCount, "image-count", 1, "quantidade de imagens (1-10)")
	flag.BoolVar(&f.TTS, "tts", false, "gera áudio a partir de texto")
	flag.StringVar(&f.TTSModel, "tts-model", "gpt-4o-mini-tts", "modelo TTS (ex: gpt-4o-mini-tts)")
	flag.StringVar(&f.TTSVoice, "tts-voice", "alloy", "voz TTS (ex: alloy, verse, shimmer)")
	flag.StringVar(&f.TTSFormat, "tts-format", "mp3", "formato do áudio (mp3|wav|opus|aac|flac|pcm)")
	flag.StringVar(&f.TTSLanguage, "tts-language", "pt-br", "idioma do áudio (ex: pt-br, en-us)")
	flag.StringVar(&f.TTSOut, "tts-out", "", "arquivo ou diretório destino para o áudio gerado")
	flag.Parse()
	if f.JSON {
		f.Format = "json"
	}
	if f.ImageCount < 1 {
		f.ImageCount = 1
	}
	if f.ImageCount > 10 {
		f.ImageCount = 10
	}
	return f
}

// ===================== Utils =====================

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func isPiped() bool {
	st, _ := os.Stdin.Stat()
	return (st.Mode() & os.ModeCharDevice) == 0
}

func readAllStdin() (string, error) {
	if !isPiped() {
		return "", errors.New("stdin is not a pipe")
	}
	b, err := io.ReadAll(os.Stdin)
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(b)), nil
}

func ensureDir(p string) { _ = os.MkdirAll(p, 0o700) }

func randJitter(d time.Duration) time.Duration {
	// Add 0-250ms jitter
	var b [2]byte
	_, _ = rand.Read(b[:])
	j := time.Duration(int(b[0])%250) * time.Millisecond
	return d + j
}

func httpClientWithProxy(proxy string) (*http.Client, error) {
	tr := &http.Transport{}
	if proxy != "" {
		u, err := url.Parse(proxy)
		if err != nil {
			return nil, err
		}
		tr.Proxy = http.ProxyURL(u)
	}
	return &http.Client{Transport: tr}, nil
}

// ===================== OpenAI Client =====================

func buildClient(apiKey, baseURL, proxy string) (openai.Client, error) {
	opts := []option.RequestOption{}
	if apiKey != "" {
		opts = append(opts, option.WithAPIKey(apiKey))
	}
	if baseURL != "" {
		opts = append(opts, option.WithBaseURL(baseURL))
	}
	if proxy != "" {
		hc, err := httpClientWithProxy(proxy)
		if err != nil {
			return openai.Client{}, err
		}
		opts = append(opts, option.WithHTTPClient(hc))
	}
	return openai.NewClient(opts...), nil
}

// ===================== Chat State =====================

type Turn struct {
	Role    string // "user" | "assistant"
	Content string
}

type Session struct {
	System string // guardamos o system separadamente
	Turns  []Turn // user/assistant
	Format string // text|markdown|json
}

func (s *Session) addSystem(sys string)  { s.System = strings.TrimSpace(sys) }
func (s *Session) addUser(u string)      { s.Turns = append(s.Turns, Turn{"user", u}) }
func (s *Session) addAssistant(a string) { s.Turns = append(s.Turns, Turn{"assistant", a}) }

func (s *Session) lastSystemContent() (string, bool) {
	if s.System != "" {
		return s.System, true
	}
	return "", false
}

// Monta as mensagens para a chamada da API.
// Se jsonMode==true, injeta uma system extra pedindo JSON estrito.
func (s *Session) messagesForAPI(jsonMode bool) []openai.ChatCompletionMessageParamUnion {
	var msgs []openai.ChatCompletionMessageParamUnion
	if s.System != "" {
		msgs = append(msgs, openai.SystemMessage(s.System))
	}
	if jsonMode {
		msgs = append(msgs, openai.SystemMessage("Responda SOMENTE um objeto JSON válido, sem texto extra."))
	}
	for _, t := range s.Turns {
		switch t.Role {
		case "user":
			msgs = append(msgs, openai.UserMessage(t.Content))
		case "assistant":
			msgs = append(msgs, openai.AssistantMessage(t.Content))
		}
	}
	return msgs
}

var (
	contextLimitPattern = regexp.MustCompile(`(?i)configured limit of\s+(\d+)\s+tokens`)
	contextInputPattern = regexp.MustCompile(`(?i)messages resulted in\s+(\d+)\s+tokens`)
)

// contextLengthDetails extracts the values returned by the API for a request
// that exceeded the input context. Keeping this based on the structured error
// text also works with OpenAI-compatible endpoints that wrap the SDK error.
func contextLengthDetails(err error) (limit, input int64, ok bool) {
	if err == nil {
		return 0, 0, false
	}
	message := err.Error()
	limitMatch := contextLimitPattern.FindStringSubmatch(message)
	inputMatch := contextInputPattern.FindStringSubmatch(message)
	if len(limitMatch) != 2 || len(inputMatch) != 2 {
		return 0, 0, false
	}
	limit, limitErr := strconv.ParseInt(limitMatch[1], 10, 64)
	input, inputErr := strconv.ParseInt(inputMatch[1], 10, 64)
	if limitErr != nil || inputErr != nil || limit <= 0 || input <= limit {
		return 0, 0, false
	}
	return limit, input, true
}

func sessionTextBytes(s *Session) int {
	total := len(s.System)
	for _, turn := range s.Turns {
		total += len(turn.Content)
	}
	return total
}

// truncateMiddleUTF8 keeps both the instruction-like beginning and the newest
// content at the end. The result never splits an UTF-8 sequence.
func truncateMiddleUTF8(text string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(text) <= maxBytes {
		return text
	}

	const marker = "\n\n[... contexto anterior removido ...]\n\n"
	if maxBytes <= len(marker)+2 {
		cut := maxBytes
		for cut > 0 && !utf8.ValidString(text[:cut]) {
			cut--
		}
		return text[:cut]
	}

	contentBytes := maxBytes - len(marker)
	headBytes := contentBytes / 3
	tailBytes := contentBytes - headBytes
	for headBytes > 0 && !utf8.ValidString(text[:headBytes]) {
		headBytes--
	}
	tailStart := len(text) - tailBytes
	for tailStart < len(text) && !utf8.ValidString(text[tailStart:]) {
		tailStart++
	}
	return text[:headBytes] + marker + text[tailStart:]
}

// truncateSessionToBytes returns an API-only copy of the session. System
// instructions are retained (capped at 25% for unusually large instructions),
// then the newest conversation turns consume the remaining budget.
func truncateSessionToBytes(source *Session, maxBytes int) (*Session, bool) {
	copySession := &Session{System: source.System, Format: source.Format}
	copySession.Turns = append([]Turn(nil), source.Turns...)
	if maxBytes <= 0 || sessionTextBytes(copySession) <= maxBytes {
		return copySession, false
	}

	systemBudget := maxBytes / 4
	if len(copySession.System) <= systemBudget {
		systemBudget = len(copySession.System)
	}
	copySession.System = truncateMiddleUTF8(copySession.System, systemBudget)
	remaining := maxBytes - len(copySession.System)

	keptReverse := make([]Turn, 0, len(copySession.Turns))
	for i := len(copySession.Turns) - 1; i >= 0 && remaining > 0; i-- {
		turn := copySession.Turns[i]
		if len(turn.Content) > remaining {
			turn.Content = truncateMiddleUTF8(turn.Content, remaining)
		}
		if turn.Content != "" {
			keptReverse = append(keptReverse, turn)
			remaining -= len(turn.Content)
		}
	}

	copySession.Turns = make([]Turn, len(keptReverse))
	for i := range keptReverse {
		copySession.Turns[len(keptReverse)-1-i] = keptReverse[i]
	}
	// An assistant message without the user turn that led to it adds little
	// useful context and can confuse the model.
	if len(copySession.Turns) > 1 && copySession.Turns[0].Role == "assistant" {
		copySession.Turns = copySession.Turns[1:]
	}
	return copySession, true
}

// ===================== Retry/Backoff =====================

// isRetryable reports whether err is transient (rate limit, 5xx, network).
// Cancellation and client errors (400, 401, 403, 404...) are never retried.
func isRetryable(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	var apiErr *openai.Error
	if errors.As(err, &apiErr) {
		return apiErr.StatusCode == http.StatusRequestTimeout ||
			apiErr.StatusCode == http.StatusTooManyRequests ||
			apiErr.StatusCode >= 500
	}
	return true // erros de rede/transporte
}

func withRetries(ctx context.Context, attempts int, fn func() error) error {
	if attempts < 1 {
		attempts = 1
	}
	var err error
	backoff := 500 * time.Millisecond
	for i := 0; i < attempts; i++ {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}
		err = fn()
		if err == nil || !isRetryable(err) {
			return err
		}
		if i < attempts-1 {
			timer := time.NewTimer(randJitter(backoff))
			select {
			case <-ctx.Done():
				timer.Stop()
				return ctx.Err()
			case <-timer.C:
			}
			backoff *= 2
			if backoff > 8*time.Second {
				backoff = 8 * time.Second
			}
		}
	}
	return err
}

// ===================== Streaming Call =====================

func streamOnce(ctx context.Context, client openai.Client, sess *Session,
	model string, temp float64, maxTokens int64) (string, error) {

	jsonMode := (strings.ToLower(sess.Format) == "json")
	requestSession := sess
	for contextAttempt := 0; contextAttempt < 3; contextAttempt++ {
		params := openai.ChatCompletionNewParams{
			Model:    shared.ChatModel(model),
			Messages: requestSession.messagesForAPI(jsonMode),
		}
		// Só envia se foi definido (>= 0). Alguns modelos não aceitam customização.
		if temp >= 0 {
			params.Temperature = openai.Float(temp)
		}
		if maxTokens > 0 {
			params.MaxCompletionTokens = openai.Int(maxTokens)
		}

		stream := client.Chat.Completions.NewStreaming(ctx, params)
		var built strings.Builder
		for stream.Next() {
			chunk := stream.Current()
			if len(chunk.Choices) == 0 {
				continue
			}
			delta := chunk.Choices[0].Delta.Content
			if delta != "" {
				built.WriteString(delta)
				fmt.Print(delta)
			}
		}
		err := stream.Err()
		_ = stream.Close()
		if err == nil {
			fmt.Println()
			return built.String(), nil
		}

		limit, input, isContextError := contextLengthDetails(err)
		if !isContextError || built.Len() > 0 {
			return "", err
		}

		// The API supplied the exact token ratio. Convert that ratio to a text
		// byte budget and leave 10% headroom for tokenization/message overhead.
		currentBytes := sessionTextBytes(requestSession)
		targetTokens := limit * 9 / 10
		byteBudget := int(int64(currentBytes) * targetTokens / input)
		trimmed, changed := truncateSessionToBytes(requestSession, byteBudget)
		if !changed {
			return "", err
		}
		fmt.Fprintf(os.Stderr,
			"aviso: contexto excedeu o limite (%d/%d tokens); reduzindo o contexto enviado e tentando novamente\n",
			input, limit)
		requestSession = trimmed
	}
	return "", errors.New("não foi possível reduzir o contexto ao limite aceito pela API")
}

// ===================== Image Generation =====================

func promptFromInputOrArgs(emptyErr, missingErr string) (string, error) {
	if isPiped() {
		text, err := readAllStdin()
		if err != nil {
			return "", err
		}
		if strings.TrimSpace(text) == "" {
			if emptyErr != "" {
				return "", errors.New(emptyErr)
			}
			return "", errors.New("entrada vazia")
		}
		return text, nil
	}
	if flag.NArg() > 0 {
		prompt := strings.TrimSpace(strings.Join(flag.Args(), " "))
		if prompt != "" {
			return prompt, nil
		}
	}
	if missingErr != "" {
		return "", errors.New(missingErr)
	}
	return "", errors.New("nenhum texto fornecido")
}

func promptForImagePrompt() (string, error) {
	return promptFromInputOrArgs(
		"stdin vazio; informe um prompt para gerar a imagem",
		"forneça um prompt via stdin ou argumento para gerar a imagem",
	)
}

func promptForTTSText() (string, error) {
	return promptFromInputOrArgs(
		"stdin vazio; informe um texto para gerar o áudio",
		"forneça um texto via stdin ou argumento para gerar o áudio",
	)
}

func generateImages(ctx context.Context, client openai.Client, prompt string, flags *Flags, proxy string) error {
	params := openai.ImageGenerateParams{
		Prompt: prompt,
	}
	if model := strings.TrimSpace(flags.ImageModel); model != "" {
		params.Model = openai.ImageModel(model)
	}
	if size := strings.TrimSpace(flags.ImageSize); size != "" {
		params.Size = openai.ImageGenerateParamsSize(size)
	}
	if quality := strings.TrimSpace(flags.ImageQuality); quality != "" {
		params.Quality = openai.ImageGenerateParamsQuality(quality)
	}
	if format := strings.TrimSpace(flags.ImageFormat); format != "" {
		params.OutputFormat = openai.ImageGenerateParamsOutputFormat(format)
	}
	if flags.ImageCount > 1 {
		params.N = openai.Int(int64(flags.ImageCount))
	}

	resp, err := client.Images.Generate(ctx, params)
	if err != nil {
		return err
	}
	if resp == nil || len(resp.Data) == 0 {
		return errors.New("nenhuma imagem retornada pela API")
	}

	defaultFormat := strings.TrimSpace(flags.ImageFormat)
	if defaultFormat == "" && resp.OutputFormat != "" {
		defaultFormat = string(resp.OutputFormat)
	}
	if defaultFormat == "" {
		defaultFormat = "png"
	}

	outPaths, err := prepareImageOutputPaths(strings.TrimSpace(flags.ImageOut), defaultFormat, len(resp.Data))
	if err != nil {
		return err
	}

	var downloadClient *http.Client
	for i, img := range resp.Data {
		target := outPaths[i]

		if err := ensureFileDirectory(target); err != nil {
			return err
		}

		imgExt := defaultFormat
		if ext := detectExtensionFromURL(img.URL); ext != "" {
			imgExt = ext
		}
		currentExt := strings.TrimPrefix(strings.ToLower(filepath.Ext(target)), ".")
		if currentExt == "" && imgExt != "" {
			target = fmt.Sprintf("%s.%s", target, imgExt)
		} else if imgExt != "" && currentExt != imgExt {
			target = strings.TrimSuffix(target, filepath.Ext(target))
			target = fmt.Sprintf("%s.%s", target, imgExt)
		}

		if err := saveGeneratedImage(ctx, img, target, proxy, &downloadClient); err != nil {
			return fmt.Errorf("falha ao salvar imagem %d: %w", i+1, err)
		}
		fmt.Println("Imagem salva em", target)
	}
	return nil
}

func prepareImageOutputPaths(out, format string, count int) ([]string, error) {
	if count < 1 {
		return nil, errors.New("quantidade de imagens inválida")
	}
	format = strings.TrimPrefix(strings.ToLower(format), ".")
	if format == "" {
		format = "png"
	}
	out = strings.TrimSpace(out)
	if out == "" {
		return defaultImagePaths(format, count), nil
	}

	if strings.HasSuffix(out, string(os.PathSeparator)) {
		dir := strings.TrimSuffix(out, string(os.PathSeparator))
		return imagePathsInsideDir(dir, format, count)
	}

	if info, err := os.Stat(out); err == nil {
		if info.IsDir() {
			return imagePathsInsideDir(out, format, count)
		}
	} else if !os.IsNotExist(err) {
		return nil, err
	}

	ext := strings.TrimPrefix(strings.ToLower(filepath.Ext(out)), ".")
	prefix := out
	if ext != "" {
		prefix = strings.TrimSuffix(out, filepath.Ext(out))
		format = ext
	}

	if count == 1 {
		if ext == "" {
			return []string{fmt.Sprintf("%s.%s", out, format)}, nil
		}
		return []string{out}, nil
	}

	paths := make([]string, count)
	for i := 0; i < count; i++ {
		paths[i] = fmt.Sprintf("%s-%d.%s", prefix, i+1, format)
	}
	return paths, nil
}

func defaultImagePaths(format string, count int) []string {
	prefix := defaultImageBasename()
	paths := make([]string, count)
	for i := 0; i < count; i++ {
		name := prefix
		if count > 1 {
			name = fmt.Sprintf("%s-%d", prefix, i+1)
		}
		paths[i] = fmt.Sprintf("%s.%s", name, format)
	}
	return paths
}

func imagePathsInsideDir(dir, format string, count int) ([]string, error) {
	if dir == "" {
		dir = "."
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	prefix := defaultImageBasename()
	paths := make([]string, count)
	for i := 0; i < count; i++ {
		name := prefix
		if count > 1 {
			name = fmt.Sprintf("%s-%d", prefix, i+1)
		}
		paths[i] = filepath.Join(dir, fmt.Sprintf("%s.%s", name, format))
	}
	return paths, nil
}

func defaultImageBasename() string {
	return fmt.Sprintf("gpt-image-%s", time.Now().Format("20060102-150405"))
}

func detectExtensionFromURL(raw string) string {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return ""
	}
	u, err := url.Parse(raw)
	if err != nil {
		return ""
	}
	ext := strings.TrimPrefix(strings.ToLower(filepath.Ext(u.Path)), ".")
	switch ext {
	case "jpg":
		return "jpeg"
	case "jpeg", "png", "webp":
		return ext
	default:
		return ""
	}
}

func ensureFileDirectory(path string) error {
	dir := filepath.Dir(path)
	if dir == "" || dir == "." || dir == string(os.PathSeparator) {
		return nil
	}
	return os.MkdirAll(dir, 0o700)
}

// maxImageDownloadBytes limita o tamanho de imagens baixadas por URL.
const maxImageDownloadBytes = 50 << 20

// maxAudioBytes limita o tamanho do áudio TTS recebido.
const maxAudioBytes = 100 << 20

func saveGeneratedImage(ctx context.Context, img openai.Image, path, proxy string, cache **http.Client) error {
	if img.B64JSON != "" {
		data, err := base64.StdEncoding.DecodeString(img.B64JSON)
		if err != nil {
			return fmt.Errorf("falha ao decodificar imagem base64: %w", err)
		}
		return os.WriteFile(path, data, 0o600)
	}
	if img.URL != "" {
		client := *cache
		if client == nil {
			hc, err := httpClientWithProxy(proxy)
			if err != nil {
				return err
			}
			client = hc
			*cache = hc
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, img.URL, nil)
		if err != nil {
			return err
		}
		resp, err := client.Do(req)
		if err != nil {
			return err
		}
		defer resp.Body.Close()
		if resp.StatusCode >= 300 {
			snippet, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
			return fmt.Errorf("download da imagem falhou (%s): %s", resp.Status, strings.TrimSpace(string(snippet)))
		}
		data, err := io.ReadAll(io.LimitReader(resp.Body, maxImageDownloadBytes+1))
		if err != nil {
			return err
		}
		if len(data) > maxImageDownloadBytes {
			return fmt.Errorf("download da imagem excede o limite de %d bytes", maxImageDownloadBytes)
		}
		return os.WriteFile(path, data, 0o600)
	}
	return errors.New("imagem sem dados (nem base64 nem URL)")
}

// ===================== Text-to-Speech =====================

func prepareAudioOutputPath(out, format string) (string, string, error) {
	format = strings.TrimPrefix(strings.ToLower(format), ".")
	if format == "" {
		format = "mp3"
	}

	out = strings.TrimSpace(out)
	if out == "" {
		return fmt.Sprintf("%s.%s", defaultAudioBasename(), format), format, nil
	}

	// treat trailing separator as directory
	if strings.HasSuffix(out, string(os.PathSeparator)) {
		dir := strings.TrimSuffix(out, string(os.PathSeparator))
		if dir == "" {
			dir = "."
		}
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return "", "", err
		}
		return filepath.Join(dir, fmt.Sprintf("%s.%s", defaultAudioBasename(), format)), format, nil
	}

	if info, err := os.Stat(out); err == nil {
		if info.IsDir() {
			if err := os.MkdirAll(out, 0o700); err != nil {
				return "", "", err
			}
			return filepath.Join(out, fmt.Sprintf("%s.%s", defaultAudioBasename(), format)), format, nil
		}
	} else if !os.IsNotExist(err) {
		return "", "", err
	}

	target := out
	if ext := strings.TrimPrefix(strings.ToLower(filepath.Ext(out)), "."); ext != "" {
		format = ext
	} else {
		target = fmt.Sprintf("%s.%s", out, format)
	}
	if err := ensureFileDirectory(target); err != nil {
		return "", "", err
	}
	return target, format, nil
}

func defaultAudioBasename() string {
	return fmt.Sprintf("gpt-audio-%s", time.Now().Format("20060102-150405"))
}

func normalizeLanguageTag(tag string) string {
	tag = strings.TrimSpace(tag)
	if tag == "" {
		return ""
	}
	tag = strings.ReplaceAll(tag, "_", "-")
	parts := strings.Split(tag, "-")
	for i, part := range parts {
		if part == "" {
			continue
		}
		if i == 0 {
			parts[i] = strings.ToLower(part)
		} else {
			parts[i] = strings.ToUpper(part)
		}
	}
	return strings.Join(parts, "-")
}

func generateSpeech(ctx context.Context, client openai.Client, text string, flags *Flags) error {
	model := strings.TrimSpace(flags.TTSModel)
	if model == "" {
		model = "gpt-4o-mini-tts"
	}
	voice := strings.TrimSpace(flags.TTSVoice)
	if voice == "" {
		voice = "alloy"
	}
	format := strings.TrimSpace(flags.TTSFormat)
	language := normalizeLanguageTag(flags.TTSLanguage)
	target, finalFormat, err := prepareAudioOutputPath(flags.TTSOut, format)
	if err != nil {
		return err
	}

	params := openai.AudioSpeechNewParams{
		Input: text,
		Model: openai.SpeechModel(model),
		Voice: openai.AudioSpeechNewParamsVoice(voice),
	}
	if finalFormat != "" {
		params.ResponseFormat = openai.AudioSpeechNewParamsResponseFormat(finalFormat)
	}
	if language != "" {
		params.Instructions = openai.String(fmt.Sprintf("Speak the text using %s.", language))
	}

	resp, err := client.Audio.Speech.New(ctx, params)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(io.LimitReader(resp.Body, maxAudioBytes+1))
	if err != nil {
		return err
	}
	if len(data) > maxAudioBytes {
		return fmt.Errorf("áudio excede o limite de %d bytes", maxAudioBytes)
	}

	if err := os.WriteFile(target, data, 0o600); err != nil {
		return err
	}
	fmt.Println("Áudio salvo em", target)
	return nil
}

// ===================== History & Transcript =====================

func historyPath() string { return filepath.Join(configDir(), "history.txt") }

func saveHistory(lines ...string) {
	ensureDir(configDir())
	f, err := os.OpenFile(historyPath(), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return
	}
	defer f.Close()
	_ = f.Chmod(0o600) // aperta permissão de históricos criados antes
	for _, l := range lines {
		_, _ = f.WriteString(l + "\n")
	}
	_, _ = f.WriteString(strings.Repeat("-", 40) + "\n")
}

func saveTranscript(path string, sess *Session) error {
	if path == "" {
		path = filepath.Join(configDir(), fmt.Sprintf("transcript-%d.md", time.Now().Unix()))
	}
	ensureDir(filepath.Dir(path))
	var b strings.Builder
	b.WriteString("# gptcli transcript\n\n")
	if sess.System != "" {
		b.WriteString("**system**:\n\n" + sess.System + "\n\n")
	}
	for _, t := range sess.Turns {
		b.WriteString(fmt.Sprintf("**%s**:\n\n%s\n\n", t.Role, t.Content))
	}
	return os.WriteFile(path, []byte(b.String()), 0o600)
}

// ===================== REPL =====================

const helpText = `Comandos:
  /help                  mostra esta ajuda
  /exit | /quit          sai do REPL
  /sys <texto>           define/atualiza a mensagem de sistema
  /format <f>            define formato: text|markdown|json
  /clear                 limpa o contexto da sessão (mantém último system)
  /save [caminho]        salva o transcript em Markdown
`

func repl(ctx context.Context, client openai.Client, sess *Session, model string,
	temp float64, maxTokens int64, noContext bool) {
	fmt.Printf("gptcli • model=%s • ctrl+c/ctrl+d para sair\n", model)
	if _, ok := sess.lastSystemContent(); ok {
		fmt.Println("(system ativo)")
	}
	in := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("> ")
		if !in.Scan() {
			break
		}
		line := strings.TrimSpace(in.Text())
		if line == "" {
			continue
		}

		if strings.HasPrefix(line, "/") {
			parts := strings.Fields(line)
			cmd := parts[0]
			switch cmd {
			case "/help":
				fmt.Print(helpText)
			case "/exit", "/quit":
				return
			case "/sys":
				text := strings.TrimSpace(strings.TrimPrefix(line, "/sys"))
				if text == "" {
					fmt.Println("uso: /sys <texto>")
					continue
				}
				sess.addSystem(text)
				fmt.Println("(system atualizado)")
			case "/format":
				if len(parts) < 2 {
					fmt.Println("uso: /format text|markdown|json")
					continue
				}
				f := strings.ToLower(parts[1])
				if f != "text" && f != "markdown" && f != "json" {
					fmt.Println("formato inválido")
					continue
				}
				sess.Format = f
				fmt.Println("(formato:", f, ")")
			case "/clear":
				var newSys string
				if sys, ok := sess.lastSystemContent(); ok {
					newSys = sys
				}
				sess.Turns = nil
				if newSys != "" {
					sess.System = newSys
				}
				fmt.Println("(contexto limpo)")
			case "/save":
				path := ""
				if len(parts) >= 2 {
					path = parts[1]
				}
				if err := saveTranscript(path, sess); err != nil {
					fmt.Println("erro:", err)
				} else {
					fmt.Println("(transcript salvo)")
				}
			default:
				fmt.Println("comando desconhecido. /help para ajuda")
			}
			continue
		}

		// Mensagem do usuário
		sess.addUser(line)

		call := func() error {
			resp, err := streamOnce(ctx, client, sess, model, temp, maxTokens)
			if err != nil {
				return err
			}
			if !noContext {
				sess.addAssistant(resp)
			} else {
				// sem contexto: remove o último user e o último assistant (se houver)
				// mantendo o system intacto
				if len(sess.Turns) >= 1 && sess.Turns[len(sess.Turns)-1].Role == "assistant" {
					sess.Turns = sess.Turns[:len(sess.Turns)-1]
				}
				if len(sess.Turns) >= 1 && sess.Turns[len(sess.Turns)-1].Role == "user" {
					sess.Turns = sess.Turns[:len(sess.Turns)-1]
				}
			}
			return nil
		}

		if err := withRetries(ctx, 4, call); err != nil {
			fmt.Fprintln(os.Stderr, "error:", err)
		}
	}
}

// ===================== Entry =====================

func main() {
	flags := parseFlags()
	cfg, _ := loadConfig()

	// Aviso amigável: se existir config.yaml mas não houver api_key, lembre o usuário
	if _, err := os.Stat(configPath()); err == nil {
		if cfg != nil && strings.TrimSpace(cfg.APIKey) == "" {
			fmt.Fprintln(os.Stderr, "nota: config.yaml encontrado mas sem 'api_key'. Use OPENAI_API_KEY ou --api-key para fornecer a chave.")
		}
	}

	// Resolve API key: flag > env > config
	apiKey := strings.TrimSpace(flags.APIKey)
	if apiKey == "" {
		apiKey = strings.TrimSpace(os.Getenv("OPENAI_API_KEY"))
	}
	if apiKey == "" && cfg != nil {
		apiKey = strings.TrimSpace(cfg.APIKey)
	}
	if apiKey == "" {
		fmt.Fprintln(os.Stderr, "defina OPENAI_API_KEY, config.yaml ou --api-key")
		os.Exit(2)
	}

	// Carrega profile do config se informado (ou default)
	prof := Profile{}
	if cfg != nil {
		name := flags.Profile
		if name == "" {
			name = cfg.Default
		}
		if name != "" {
			if p, ok := cfg.Profiles[name]; ok {
				prof = p
			}
		}
	}

	// Merge: flags sobrescrevem profile
	model := chooseNonEmpty(flags.Model, prof.Model, "gpt-6.1-terra")
	system := chooseNonEmpty(flags.System, prof.System, "")
	profTemp := -1.0
	if prof.Temp != nil {
		profTemp = *prof.Temp
	}
	temp := chooseTemp(flags.Temp, profTemp, -1) // -1 = omitir 'temperature'
	baseURL := chooseNonEmpty(flags.BaseURL, prof.BaseURL, "")
	proxy := chooseNonEmpty(flags.Proxy, prof.Proxy, "")
	format := chooseNonEmpty(flags.Format, prof.Format, "text")
	maxTokens := chooseInt64(flags.MaxTokens, int64(prof.MaxTokens), 0)

	client, err := buildClient(apiKey, baseURL, proxy)
	must(err)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	sess := &Session{Format: strings.ToLower(format)}
	sess.addSystem(system)

	if flags.Image && flags.TTS {
		fmt.Fprintln(os.Stderr, "--image e --tts não podem ser usados juntos")
		os.Exit(2)
	}

	if flags.Image {
		if flags.Repl {
			fmt.Fprintln(os.Stderr, "--image não é compatível com --repl")
			os.Exit(2)
		}
		prompt, err := promptForImagePrompt()
		if err != nil {
			fmt.Fprintln(os.Stderr, "error:", err)
			os.Exit(2)
		}
		call := func() error {
			return generateImages(ctx, client, prompt, flags, proxy)
		}
		must(withRetries(ctx, 4, call))
		saveHistory("IMG: " + prompt)
		return
	}

	if flags.TTS {
		if flags.Repl {
			fmt.Fprintln(os.Stderr, "--tts não é compatível com --repl")
			os.Exit(2)
		}
		text, err := promptForTTSText()
		if err != nil {
			fmt.Fprintln(os.Stderr, "error:", err)
			os.Exit(2)
		}
		call := func() error {
			return generateSpeech(ctx, client, text, flags)
		}
		must(withRetries(ctx, 4, call))
		voiceLabel := strings.TrimSpace(flags.TTSVoice)
		if voiceLabel == "" {
			voiceLabel = "alloy"
		}
		langLabel := normalizeLanguageTag(flags.TTSLanguage)
		if langLabel == "" {
			langLabel = "-"
		}
		saveHistory(fmt.Sprintf("TTS (%s, %s): %s", langLabel, voiceLabel, text))
		return
	}

	// I/O modos: pipe > args > REPL/Help
	if isPiped() {
		piped, err := readAllStdin()
		must(err)
		sess.addUser(piped)
		call := func() error {
			resp, err := streamOnce(ctx, client, sess, model, temp, maxTokens)
			if err != nil {
				return err
			}
			sess.addAssistant(resp)
			return nil
		}
		must(withRetries(ctx, 4, call))
		saveHistory("Q: " + piped)
		return
	}

	if flag.NArg() > 0 {
		prompt := strings.TrimSpace(strings.Join(flag.Args(), " "))
		sess.addUser(prompt)
		call := func() error {
			resp, err := streamOnce(ctx, client, sess, model, temp, maxTokens)
			if err != nil {
				return err
			}
			sess.addAssistant(resp)
			return nil
		}
		must(withRetries(ctx, 4, call))
		saveHistory("Q: " + prompt)
		return
	}

	if flags.Repl {
		repl(ctx, client, sess, model, temp, maxTokens, flags.NoContext)
		return
	}

	// Sem params: mostra help e sai com código 2
	flag.Usage()
	os.Exit(2)
}

// ===================== Helpers =====================

func chooseNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}

// Temp: usa sentinela -1 para "não enviar"
func chooseTemp(flagVal, profVal, fallback float64) float64 {
	if flagVal >= 0 {
		return flagVal
	}
	if profVal >= 0 {
		return profVal
	}
	return fallback // normalmente -1
}

func chooseInt64(vals ...int64) int64 {
	for _, v := range vals {
		if v != 0 {
			return v
		}
	}
	return 0
}
