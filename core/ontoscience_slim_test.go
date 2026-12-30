package bifrost

import (
	"testing"

	"github.com/maximhq/bifrost/core/schemas"
)

func TestOntoScienceSlimAllowsOnlyOpenAIBaseProvider(t *testing.T) {
	if !IsSupportedBaseProvider(schemas.OpenAI) {
		t.Fatal("OpenAI-compatible custom providers must remain available")
	}
	for _, provider := range []schemas.ModelProvider{schemas.Anthropic, schemas.Gemini, schemas.Bedrock} {
		if IsSupportedBaseProvider(provider) {
			t.Errorf("provider %q unexpectedly remains available as a base provider", provider)
		}
	}
}
