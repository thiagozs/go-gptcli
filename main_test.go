package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"unicode/utf8"

	openai "github.com/openai/openai-go/v2"
	yaml "gopkg.in/yaml.v3"
)

func TestContextLengthDetails(t *testing.T) {
	err := errors.New(`400 Bad Request {"message":"Input tokens exceed the configured limit of 272000 tokens. Your messages resulted in 328305 tokens.","code":"context_length_exceeded"}`)
	limit, input, ok := contextLengthDetails(err)
	if !ok || limit != 272000 || input != 328305 {
		t.Fatalf("got limit=%d input=%d ok=%v", limit, input, ok)
	}
}

func TestContextLengthDetailsRejectsOtherErrors(t *testing.T) {
	if _, _, ok := contextLengthDetails(errors.New("429 rate limit exceeded")); ok {
		t.Fatal("non-context error was accepted")
	}
}

func TestTruncateMiddleUTF8(t *testing.T) {
	input := strings.Repeat("áção ", 100)
	got := truncateMiddleUTF8(input, 120)
	if len(got) > 120 {
		t.Fatalf("result has %d bytes; want <= 120", len(got))
	}
	if !utf8.ValidString(got) {
		t.Fatal("result is not valid UTF-8")
	}
	if !strings.Contains(got, "contexto anterior removido") {
		t.Fatal("result does not contain truncation marker")
	}
}

func TestTruncateSessionKeepsSystemAndNewestTurn(t *testing.T) {
	sess := &Session{
		System: "instrução",
		Format: "text",
		Turns: []Turn{
			{Role: "user", Content: strings.Repeat("old ", 100)},
			{Role: "assistant", Content: strings.Repeat("answer ", 100)},
			{Role: "user", Content: "pergunta mais recente"},
		},
	}
	got, changed := truncateSessionToBytes(sess, 100)
	if !changed {
		t.Fatal("session was not truncated")
	}
	if got.System != sess.System {
		t.Fatalf("system changed: %q", got.System)
	}
	if len(got.Turns) == 0 || got.Turns[len(got.Turns)-1].Content != "pergunta mais recente" {
		t.Fatalf("newest turn was not preserved: %#v", got.Turns)
	}
	if sessionTextBytes(got) > 100 {
		t.Fatalf("session has %d bytes; want <= 100", sessionTextBytes(got))
	}
	if sess.Turns[0].Content != strings.Repeat("old ", 100) {
		t.Fatal("source session was mutated")
	}
}

func TestStreamOnceRetriesWithReducedContext(t *testing.T) {
	requestSizes := make([]int, 0, 2)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Errorf("decode request: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		size := 0
		for _, message := range body.Messages {
			size += len(message.Content)
		}
		requestSizes = append(requestSizes, size)

		if len(requestSizes) == 1 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = fmt.Fprint(w, `{"error":{"message":"Input tokens exceed the configured limit of 100 tokens. Your messages resulted in 200 tokens.","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}}`)
			return
		}

		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {\"id\":\"chatcmpl-test\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"test\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n")
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer server.Close()

	client, err := buildClient("test-key", server.URL+"/v1", "")
	if err != nil {
		t.Fatal(err)
	}
	sess := &Session{Turns: []Turn{{Role: "user", Content: strings.Repeat("conteudo ", 100)}}}
	response, err := streamOnce(context.Background(), client, sess, "test-model", -1, 0)
	if err != nil {
		t.Fatal(err)
	}
	if response != "ok" {
		t.Fatalf("response = %q; want ok", response)
	}
	if len(requestSizes) != 2 {
		t.Fatalf("got %d requests; want 2", len(requestSizes))
	}
	if requestSizes[1] >= requestSizes[0] {
		t.Fatalf("second request was not reduced: %v", requestSizes)
	}
}

func TestIsRetryable(t *testing.T) {
	if isRetryable(context.Canceled) || isRetryable(nil) {
		t.Fatal("cancelamento/nil não devem ser retentados")
	}
	if isRetryable(&openai.Error{StatusCode: 401}) || isRetryable(&openai.Error{StatusCode: 400}) {
		t.Fatal("erros 4xx não devem ser retentados")
	}
	if !isRetryable(&openai.Error{StatusCode: 429}) || !isRetryable(&openai.Error{StatusCode: 503}) {
		t.Fatal("429 e 5xx devem ser retentados")
	}
}

func TestWithRetriesStopsOnPermanentError(t *testing.T) {
	calls := 0
	err := withRetries(context.Background(), 4, func() error {
		calls++
		return &openai.Error{StatusCode: 401}
	})
	if err == nil || calls != 1 {
		t.Fatalf("esperava 1 chamada e erro, obteve %d (%v)", calls, err)
	}
}

func TestProfileTempAbsentIsNil(t *testing.T) {
	var cfg Config
	if err := yaml.Unmarshal([]byte("profiles:\n  a:\n    model: m\n  b:\n    temp: 0.3\n"), &cfg); err != nil {
		t.Fatal(err)
	}
	if cfg.Profiles["a"].Temp != nil {
		t.Fatal("temp ausente deveria ser nil")
	}
	if p := cfg.Profiles["b"].Temp; p == nil || *p != 0.3 {
		t.Fatal("temp 0.3 não lido")
	}
}
