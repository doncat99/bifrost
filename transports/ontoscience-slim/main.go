package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const maxControlBody = 1 << 20
const maxInferenceBody = 64 << 20

type appConfig struct {
	AuthConfig struct {
		AdminUsername string `json:"admin_username"`
		AdminPassword string `json:"admin_password"`
		IsEnabled     bool   `json:"is_enabled"`
	} `json:"auth_config"`
}

type providerConfig struct {
	Provider       string           `json:"provider"`
	NetworkConfig  networkConfig    `json:"network_config"`
	CustomProvider map[string]any   `json:"custom_provider_config"`
	Keys           []map[string]any `json:"keys,omitempty"`
}

type networkConfig struct {
	BaseURL                        string            `json:"base_url"`
	DefaultRequestTimeoutInSeconds int               `json:"default_request_timeout_in_seconds"`
	RequestPathOverrides           map[string]string `json:"request_path_overrides"`
}

type gateway struct {
	username  string
	password  string
	mu        sync.RWMutex
	providers map[string]providerConfig
	client    *http.Client
}

func main() {
	host := flag.String("host", "127.0.0.1", "Host to bind")
	port := flag.String("port", "8080", "Port to bind")
	appDir := flag.String("app-dir", ".", "Application data directory")
	_ = flag.String("log-level", "error", "Accepted for compatibility with the packaged launcher")
	flag.Parse()

	data, err := os.ReadFile(filepath.Join(*appDir, "config.json"))
	if err != nil {
		log.Fatal(err)
	}
	var config appConfig
	if err := json.Unmarshal(data, &config); err != nil {
		log.Fatal(err)
	}
	if !config.AuthConfig.IsEnabled || config.AuthConfig.AdminUsername == "" || config.AuthConfig.AdminPassword == "" {
		log.Fatal("enabled loopback admin credentials are required")
	}

	g := &gateway{username: config.AuthConfig.AdminUsername, password: config.AuthConfig.AdminPassword,
		providers: make(map[string]providerConfig), client: &http.Client{Transport: http.DefaultTransport}}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
	mux.Handle("/api/providers", g.auth(http.HandlerFunc(g.providersHandler)))
	mux.Handle("/api/providers/", g.auth(http.HandlerFunc(g.providerHandler)))
	mux.Handle("/v1/", g.auth(http.HandlerFunc(g.inferenceHandler)))

	server := &http.Server{Addr: net.JoinHostPort(*host, *port), Handler: mux, ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout: 90 * time.Second, MaxHeaderBytes: 1 << 20}
	log.Fatal(server.ListenAndServe())
}

func (g *gateway) auth(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		username, password, ok := r.BasicAuth()
		if !ok || subtle.ConstantTimeCompare([]byte(username), []byte(g.username)) != 1 ||
			subtle.ConstantTimeCompare([]byte(password), []byte(g.password)) != 1 {
			w.Header().Set("WWW-Authenticate", `Basic realm="OntoScience model gateway"`)
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (g *gateway) providersHandler(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodPost:
		var value providerConfig
		if err := decodeJSON(w, r, &value, maxControlBody); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		if err := validateProvider(value); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		g.mu.Lock()
		if _, exists := g.providers[value.Provider]; exists {
			g.mu.Unlock()
			writeError(w, http.StatusConflict, "provider already exists")
			return
		}
		g.providers[value.Provider] = value
		g.mu.Unlock()
		writeJSON(w, http.StatusCreated, map[string]any{"provider": value.Provider})
	default:
		w.Header().Set("Allow", http.MethodPost)
		w.WriteHeader(http.StatusMethodNotAllowed)
	}
}

func (g *gateway) providerHandler(w http.ResponseWriter, r *http.Request) {
	parts := strings.Split(strings.TrimPrefix(r.URL.Path, "/api/providers/"), "/")
	if len(parts) < 1 || parts[0] == "" || strings.Contains(parts[0], "..") {
		writeError(w, http.StatusNotFound, "provider not found")
		return
	}
	name, err := url.PathUnescape(parts[0])
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid provider id")
		return
	}
	if len(parts) == 1 {
		g.providerConfigHandler(w, r, name)
		return
	}
	if len(parts) == 2 && parts[1] == "keys" {
		g.providerKeysHandler(w, r, name, "")
		return
	}
	if len(parts) == 3 && parts[1] == "keys" {
		keyID, decodeErr := url.PathUnescape(parts[2])
		if decodeErr != nil || keyID == "" {
			writeError(w, http.StatusBadRequest, "invalid key id")
			return
		}
		g.providerKeysHandler(w, r, name, keyID)
		return
	}
	writeError(w, http.StatusNotFound, "route not found")
}

func (g *gateway) providerConfigHandler(w http.ResponseWriter, r *http.Request, name string) {
	switch r.Method {
	case http.MethodGet:
		g.mu.RLock()
		value, ok := g.providers[name]
		g.mu.RUnlock()
		if !ok {
			writeError(w, http.StatusNotFound, "provider not found")
			return
		}
		writeJSON(w, http.StatusOK, value)
	case http.MethodPut:
		var update providerConfig
		if err := decodeJSON(w, r, &update, maxControlBody); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		update.Provider = name
		if err := validateProvider(update); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		g.mu.Lock()
		current, ok := g.providers[name]
		if ok {
			update.Keys = current.Keys
			g.providers[name] = update
		}
		g.mu.Unlock()
		if !ok {
			writeError(w, http.StatusNotFound, "provider not found")
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"provider": name})
	default:
		w.Header().Set("Allow", "GET, PUT")
		w.WriteHeader(http.StatusMethodNotAllowed)
	}
}

func (g *gateway) providerKeysHandler(w http.ResponseWriter, r *http.Request, name, keyID string) {
	g.mu.Lock()
	defer g.mu.Unlock()
	value, ok := g.providers[name]
	if !ok {
		writeError(w, http.StatusNotFound, "provider not found")
		return
	}
	switch r.Method {
	case http.MethodGet:
		if keyID != "" {
			for _, key := range value.Keys {
				if fmt.Sprint(key["id"]) == keyID {
					writeJSON(w, http.StatusOK, key)
					return
				}
			}
			writeError(w, http.StatusNotFound, "key not found")
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"keys": value.Keys})
	case http.MethodPost:
		if keyID != "" {
			writeError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var key map[string]any
		if err := decodeJSON(w, r, &key, maxControlBody); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		if id := fmt.Sprint(key["id"]); id == "" || id == "<nil>" {
			idBytes := make([]byte, 16)
			if _, err := rand.Read(idBytes); err != nil {
				writeError(w, http.StatusInternalServerError, "could not allocate key id")
				return
			}
			key["id"] = hex.EncodeToString(idBytes)
		}
		if strings.TrimSpace(fmt.Sprint(key["name"])) == "" {
			writeError(w, http.StatusBadRequest, "key name is required")
			return
		}
		value.Keys = append(value.Keys, key)
		g.providers[name] = value
		writeJSON(w, http.StatusCreated, key)
	case http.MethodPut:
		if keyID == "" {
			writeError(w, http.StatusMethodNotAllowed, "method not allowed")
			return
		}
		var key map[string]any
		if err := decodeJSON(w, r, &key, maxControlBody); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		found := false
		for i := range value.Keys {
			if fmt.Sprint(value.Keys[i]["id"]) == keyID {
				value.Keys[i] = key
				found = true
				break
			}
		}
		if !found {
			writeError(w, http.StatusNotFound, "key not found")
			return
		}
		g.providers[name] = value
		writeJSON(w, http.StatusOK, key)
	default:
		w.Header().Set("Allow", "GET, POST, PUT")
		w.WriteHeader(http.StatusMethodNotAllowed)
	}
}

func (g *gateway) inferenceHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		w.WriteHeader(http.StatusMethodNotAllowed)
		return
	}
	pathType, ok := inferenceType(r.URL.Path)
	if !ok {
		writeError(w, http.StatusNotFound, "unsupported inference route")
		return
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxInferenceBody))
	if err != nil {
		writeError(w, http.StatusRequestEntityTooLarge, "request body exceeds gateway limit")
		return
	}
	var request map[string]json.RawMessage
	if err := json.Unmarshal(body, &request); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON request")
		return
	}
	var requestedModel string
	if err := json.Unmarshal(request["model"], &requestedModel); err != nil || requestedModel == "" {
		writeError(w, http.StatusBadRequest, "model is required")
		return
	}
	providerName, _, ok := splitModel(requestedModel)
	if !ok {
		writeError(w, http.StatusBadRequest, "model must be provider/index")
		return
	}
	g.mu.RLock()
	provider, exists := g.providers[providerName]
	g.mu.RUnlock()
	if !exists || len(provider.Keys) == 0 {
		writeError(w, http.StatusServiceUnavailable, "relay provider is not configured")
		return
	}
	if ticket := relayTicket(r.Header); ticket == "" {
		writeError(w, http.StatusForbidden, "relay ticket is required")
		return
	}
	path := provider.NetworkConfig.RequestPathOverrides[pathType]
	if path == "" {
		path = r.URL.Path
	}
	baseURL, err := parseLoopbackBaseURL(provider.NetworkConfig.BaseURL)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	fallbacks := []string{}
	if raw, ok := request["fallbacks"]; ok {
		if err := json.Unmarshal(raw, &fallbacks); err != nil {
			writeError(w, http.StatusBadRequest, "fallbacks must be a string array")
			return
		}
		delete(request, "fallbacks")
	}
	models := append([]string{requestedModel}, fallbacks...)
	for index, candidate := range models {
		candidateProvider, candidateModel, valid := splitModel(candidate)
		if !valid || candidateProvider != providerName {
			writeError(w, http.StatusBadRequest, "fallback model must use the configured provider")
			return
		}
		modelJSON, _ := json.Marshal(candidateModel)
		request["model"] = modelJSON
		outBody, marshalErr := json.Marshal(request)
		if marshalErr != nil {
			writeError(w, http.StatusBadRequest, "invalid request")
			return
		}
		upstreamURL := strings.TrimRight(baseURL, "/") + path
		attemptContext := r.Context()
		cancelAttempt := func() {}
		if timeout := provider.NetworkConfig.DefaultRequestTimeoutInSeconds; timeout > 0 {
			attemptContext, cancelAttempt = context.WithCancel(attemptContext)
		}
		upstream, reqErr := http.NewRequestWithContext(attemptContext, http.MethodPost, upstreamURL, bytes.NewReader(outBody))
		if reqErr != nil {
			cancelAttempt()
			writeError(w, http.StatusBadRequest, "invalid upstream request")
			return
		}
		copyRequestHeaders(upstream.Header, r.Header)
		upstream.Header.Set("Content-Type", "application/json")
		upstream.Header.Set("X-Ontoscience-Ticket", relayTicket(r.Header))
		var headerTimeout *time.Timer
		if timeout := provider.NetworkConfig.DefaultRequestTimeoutInSeconds; timeout > 0 {
			headerTimeout = time.AfterFunc(time.Duration(timeout)*time.Second, cancelAttempt)
		}
		response, doErr := g.client.Do(upstream)
		if headerTimeout != nil {
			headerTimeout.Stop()
		}
		if doErr != nil {
			cancelAttempt()
			if index < len(models)-1 && r.Context().Err() == nil {
				continue
			}
			writeError(w, http.StatusBadGateway, "relay request failed")
			return
		}
		if response.StatusCode >= 400 && index < len(models)-1 {
			_, _ = io.Copy(io.Discard, io.LimitReader(response.Body, maxControlBody))
			response.Body.Close()
			cancelAttempt()
			continue
		}
		copyResponseHeaders(w.Header(), response.Header)
		w.WriteHeader(response.StatusCode)
		if err := copyResponseBody(w, response.Body); err != nil && !errors.Is(err, context.Canceled) {
			log.Printf("relay response copy failed: %v", err)
		}
		response.Body.Close()
		cancelAttempt()
		return
	}
	writeError(w, http.StatusBadGateway, "all relay attempts failed")
}

func copyResponseBody(w http.ResponseWriter, body io.Reader) error {
	buffer := make([]byte, 32*1024)
	flusher, canFlush := w.(http.Flusher)
	for {
		n, readErr := body.Read(buffer)
		if n > 0 {
			if _, writeErr := w.Write(buffer[:n]); writeErr != nil {
				return writeErr
			}
			if canFlush {
				flusher.Flush()
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				return nil
			}
			return readErr
		}
	}
}

func inferenceType(path string) (string, bool) {
	switch path {
	case "/v1/chat/completions":
		return "chat_completion", true
	case "/v1/embeddings":
		return "embedding", true
	case "/v1/images/generations":
		return "image_generation", true
	default:
		return "", false
	}
}

func splitModel(value string) (string, string, bool) {
	provider, model, found := strings.Cut(value, "/")
	return provider, model, found && provider != "" && model != ""
}

func relayTicket(header http.Header) string {
	for name, values := range header {
		if strings.EqualFold(name, "X-Bf-Eh-X-Ontoscience-Ticket") && len(values) > 0 {
			return values[0]
		}
	}
	return ""
}

func copyRequestHeaders(destination, source http.Header) {
	for name, values := range source {
		if strings.EqualFold(name, "Authorization") || strings.EqualFold(name, "Content-Length") ||
			strings.EqualFold(name, "X-Bf-Eh-X-Ontoscience-Ticket") {
			continue
		}
		for _, value := range values {
			destination.Add(name, value)
		}
	}
}

func copyResponseHeaders(destination, source http.Header) {
	for _, name := range []string{"Content-Type", "Cache-Control", "Content-Encoding", "X-Request-Id"} {
		for _, value := range source.Values(name) {
			destination.Add(name, value)
		}
	}
}

func validateProvider(value providerConfig) error {
	if value.Provider == "" || value.CustomProvider["base_provider_type"] != "openai" {
		return errors.New("only named OpenAI-compatible custom providers are supported")
	}
	if _, err := parseLoopbackBaseURL(value.NetworkConfig.BaseURL); err != nil {
		return err
	}
	for _, path := range value.NetworkConfig.RequestPathOverrides {
		if !strings.HasPrefix(path, "/") || strings.HasPrefix(path, "//") {
			return errors.New("request path override must be an absolute path")
		}
	}
	return nil
}

func parseLoopbackBaseURL(value string) (string, error) {
	parsed, err := url.Parse(value)
	if err != nil || parsed.Scheme != "http" || parsed.Hostname() == "" || parsed.User != nil || parsed.RawQuery != "" || parsed.Fragment != "" {
		return "", errors.New("relay base URL must be a local HTTP URL")
	}
	ip := net.ParseIP(parsed.Hostname())
	if parsed.Hostname() != "localhost" && (ip == nil || !ip.IsLoopback()) {
		return "", errors.New("relay base URL must use loopback")
	}
	return strings.TrimRight(parsed.String(), "/"), nil
}

func decodeJSON(w http.ResponseWriter, r *http.Request, destination any, limit int64) error {
	defer r.Body.Close()
	data, err := io.ReadAll(http.MaxBytesReader(w, r.Body, limit))
	if err != nil {
		return err
	}
	return json.Unmarshal(data, destination)
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, map[string]any{"error": map[string]string{"message": message}})
}
