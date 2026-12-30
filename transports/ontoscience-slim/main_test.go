package main

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

const testProvider = "ontoscience-relay"

func newTestGateway(baseURL string) *gateway {
	return &gateway{username: "user", password: "secret", providers: map[string]providerConfig{
		testProvider: {Provider: testProvider, NetworkConfig: networkConfig{BaseURL: baseURL, RequestPathOverrides: map[string]string{
			"chat_completion": "/v1/chat/completions", "chat_completion_stream": "/v1/chat/completions",
			"embedding": "/v1/embeddings", "image_generation": "/v1/images/generations",
		}}, CustomProvider: map[string]any{"base_provider_type": "openai"}, Keys: []map[string]any{{"id": "scoped-daemon-relay",
			"name": "scoped-daemon-relay", "value": "relay-ticket-required"}}},
	}, client: http.DefaultClient}
}

func basicAuth(r *http.Request) {
	r.Header.Set("Authorization", "Basic "+base64.StdEncoding.EncodeToString([]byte("user:secret")))
}

func TestConfigContractAndAuth(t *testing.T) {
	g := newTestGateway("http://127.0.0.1:12345/relay")
	handler := http.NewServeMux()
	handler.Handle("/api/providers", g.auth(http.HandlerFunc(g.providersHandler)))
	handler.Handle("/api/providers/", g.auth(http.HandlerFunc(g.providerHandler)))

	unauthorized := httptest.NewRecorder()
	handler.ServeHTTP(unauthorized, httptest.NewRequest(http.MethodGet, "/api/providers/"+testProvider, nil))
	if unauthorized.Code != http.StatusUnauthorized {
		t.Fatalf("unauthorized config request returned %d", unauthorized.Code)
	}

	request := httptest.NewRequest(http.MethodPost, "/api/providers", strings.NewReader(`{"provider":"custom","network_config":{"base_url":"http://127.0.0.1:12345/relay"},"custom_provider_config":{"base_provider_type":"openai"},"keys":[{"id":"key-1","name":"scoped-daemon-relay","value":"relay-ticket-required"}]}`))
	basicAuth(request)
	created := httptest.NewRecorder()
	handler.ServeHTTP(created, request)
	if created.Code != http.StatusCreated {
		t.Fatalf("provider creation returned %d: %s", created.Code, created.Body.String())
	}

	keysRequest := httptest.NewRequest(http.MethodGet, "/api/providers/custom/keys", nil)
	basicAuth(keysRequest)
	keys := httptest.NewRecorder()
	handler.ServeHTTP(keys, keysRequest)
	if keys.Code != http.StatusOK || !strings.Contains(keys.Body.String(), "key-1") {
		t.Fatalf("key lookup returned %d: %s", keys.Code, keys.Body.String())
	}

	badProvider := httptest.NewRequest(http.MethodPost, "/api/providers", strings.NewReader(`{"provider":"external","network_config":{"base_url":"https://example.com"},"custom_provider_config":{"base_provider_type":"openai"}}`))
	basicAuth(badProvider)
	bad := httptest.NewRecorder()
	handler.ServeHTTP(bad, badProvider)
	if bad.Code != http.StatusBadRequest {
		t.Fatalf("non-loopback relay base URL returned %d", bad.Code)
	}
}

func TestInferencePathsRewriteModelAndStreamResponse(t *testing.T) {
	paths := []struct {
		path string
		want string
		body string
	}{
		{"/v1/chat/completions", "/v1/chat/completions", `{"model":"ontoscience-relay/0","messages":[],"stream":true}`},
		{"/v1/embeddings", "/v1/embeddings", `{"model":"ontoscience-relay/0","input":"test"}`},
		{"/v1/images/generations", "/v1/images/generations", `{"model":"ontoscience-relay/0","prompt":"test"}`},
	}
	for _, test := range paths {
		t.Run(test.path, func(t *testing.T) {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != test.want {
					t.Errorf("upstream path = %q", r.URL.Path)
				}
				var body map[string]any
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Errorf("decode upstream request: %v", err)
				}
				if body["model"] != "0" {
					t.Errorf("upstream model = %#v", body["model"])
				}
				if r.Header.Get("X-Ontoscience-Ticket") != "ticket-1" {
					t.Errorf("relay ticket = %q", r.Header.Get("X-Ontoscience-Ticket"))
				}
				if r.Header.Get("Authorization") != "" {
					t.Errorf("local admin authorization leaked upstream")
				}
				w.Header().Set("Content-Type", "text/event-stream")
				w.WriteHeader(http.StatusOK)
				_, _ = fmt.Fprint(w, "data: {\"ok\":true}\n\ndata: [DONE]\n\n")
			}))
			defer upstream.Close()
			g := newTestGateway(upstream.URL)
			r := httptest.NewRequest(http.MethodPost, test.path, strings.NewReader(test.body))
			basicAuth(r)
			r.Header.Set("X-Bf-Eh-X-Ontoscience-Ticket", "ticket-1")
			w := httptest.NewRecorder()
			g.auth(http.HandlerFunc(g.inferenceHandler)).ServeHTTP(w, r)
			if w.Code != http.StatusOK || w.Body.String() != "data: {\"ok\":true}\n\ndata: [DONE]\n\n" {
				t.Fatalf("inference returned %d: %q", w.Code, w.Body.String())
			}
		})
	}
}

func TestInferenceFallbackRewritesNextModel(t *testing.T) {
	var attempts []string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatalf("decode upstream request: %v", err)
		}
		model := fmt.Sprint(body["model"])
		attempts = append(attempts, model)
		if model == "0" {
			http.Error(w, `{"error":{"message":"retry"}}`, http.StatusServiceUnavailable)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"ok":true}`)
	}))
	defer upstream.Close()
	g := newTestGateway(upstream.URL)
	r := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"ontoscience-relay/0","fallbacks":["ontoscience-relay/1"],"messages":[]}`))
	basicAuth(r)
	r.Header.Set("X-Bf-Eh-X-Ontoscience-Ticket", "ticket-1")
	w := httptest.NewRecorder()
	g.auth(http.HandlerFunc(g.inferenceHandler)).ServeHTTP(w, r)
	if w.Code != http.StatusOK || strings.Join(attempts, ",") != "0,1" {
		t.Fatalf("fallback returned %d after models %v: %s", w.Code, attempts, w.Body.String())
	}
}
