package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/yetone/magpie/internal/provider"
	"github.com/yetone/magpie/internal/usage"
)

func fastContinuationPause(t *testing.T) {
	t.Helper()
	pause := retryPause
	retryPause = time.Millisecond
	t.Cleanup(func() { retryPause = pause })
}

// passthroughContinuationServer points a provider whose only API is Chat at
// f, and answers a Chat request for its model: the client's and the
// upstream's protocol are the same, so the reply goes through passthrough,
// not a translation.
func passthroughContinuationServer(t *testing.T, model string, f *cutChat) (int, string) {
	t.Helper()
	fastContinuationPause(t)
	fresh(t)
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { f.serve(t, w, r) }))
	t.Cleanup(up.Close)
	p := provider.Provider{ID: "up", Name: "UP", Key: "k", Models: []string{model}, Chat: up.URL + "/v1"}
	if err := provider.Save(p); err != nil {
		t.Fatal(err)
	}
	return post(t, "/v1/chat/completions", `{"model":"up/`+model+`","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
}

// A same-API (passthrough) reply the upstream cut after some text goes on:
// the same conversation is asked again with what the client has sent back,
// in the vendor's own prefill mode, its reasoning carried with it and not
// shown a second time, and only what is new goes to the client — the
// continuation a translated reply gets (TestStreamCutMidReplyContinues), on
// the path that lacked it.
func TestPassthroughChatCutGoesOn(t *testing.T) {
	f := &cutChat{
		cuts:  map[int][]string{0: {chatThink("deepseek-chat", "think-1"), chatText("deepseek-chat", "Hello wor")}},
		whole: []string{chatThink("deepseek-chat", "think-2"), chatText("deepseek-chat", "ld!"), chatStop("deepseek-chat")},
	}
	code, body := passthroughContinuationServer(t, "deepseek-chat", f)
	if code != 200 {
		t.Fatalf("status = %d, want 200; body: %s", code, body)
	}
	if f.calls() != 2 {
		t.Fatalf("the cut reply wasn't asked of the same conversation again: %d calls", f.calls())
	}
	m := f.lastAssistant(t, 1)
	if m == nil || m["content"] != "Hello wor" || m["reasoning_content"] != "think-1" || m["prefix"] != true {
		t.Fatalf("the second ask didn't carry what the client has to go on from, in DeepSeek's prefix mode: %v", m)
	}
	if got := f.path(1); got != "/beta/chat/completions" {
		t.Fatalf("DeepSeek's prefix mode was asked at %q, not under /beta", got)
	}
	if got := chatThinkOf(body); got != "think-1" {
		t.Fatalf("client's thinking = %q, want %q", got, "think-1")
	}
	if got := chatTextOf(body); got != "Hello world!" {
		t.Fatalf("client's text = %q, want %q", got, "Hello world!")
	}
	if strings.Contains(body, `"error"`) {
		t.Fatalf("the client was told an error for a reply that went on: %s", body)
	}
}

// A reply that says what it was prefilled with again before going on — in
// separate chunks or inside one chunk that carries both the echo and the new
// text — has the echo dropped: the client reads the text once.
func TestPassthroughChatCutContinuationEchoDropped(t *testing.T) {
	for name, whole := range map[string][]string{
		"split":  {chatText("kimi-k3", "hel"), chatText("kimi-k3", "lo"), chatStop("kimi-k3")},
		"joined": {chatText("kimi-k3", "he"), chatText("kimi-k3", "llo"), chatStop("kimi-k3")},
		"single": {chatText("kimi-k3", "hello"), chatStop("kimi-k3")},
	} {
		t.Run(name, func(t *testing.T) {
			f := &cutChat{
				cuts:  map[int][]string{0: {chatText("kimi-k3", "hel")}},
				whole: whole,
			}
			code, body := passthroughContinuationServer(t, "kimi-k3", f)
			if code != 200 {
				t.Fatalf("status = %d, want 200; body: %s", code, body)
			}
			if f.calls() != 2 {
				t.Fatalf("calls = %d, want 2", f.calls())
			}
			if m := f.lastAssistant(t, 1); m == nil || m["content"] != "hel" || m["partial"] != true {
				t.Fatalf("the second ask didn't carry the prefill in Kimi's partial mode: %v", m)
			}
			if got := chatTextOf(body); got != "hello" {
				t.Fatalf("client's text = %q, want %q (echo not dropped)", got, "hello")
			}
		})
	}
}

// A passthrough Chat reply cut while it was only thinking goes on from the
// thinking the client has, in the vendor's own prefill mode; the client
// reads its thinking once, then the answer (TestStreamCutMidThinkingContinues).
func TestPassthroughChatCutMidThinkingGoesOn(t *testing.T) {
	f := &cutChat{
		cuts:  map[int][]string{0: {chatThink("kimi-k3", "think-1")}},
		whole: []string{chatThink("kimi-k3", "rethink"), chatText("kimi-k3", "done"), chatStop("kimi-k3")},
	}
	code, body := passthroughContinuationServer(t, "kimi-k3", f)
	if code != 200 {
		t.Fatalf("status = %d, want 200; body: %s", code, body)
	}
	if f.calls() != 2 {
		t.Fatalf("calls = %d, want 2", f.calls())
	}
	if m := f.lastAssistant(t, 1); m == nil || m["reasoning_content"] != "think-1" || m["partial"] != true {
		t.Fatalf("the second ask didn't carry the thinking in Kimi's partial mode: %v", m)
	}
	if got := chatThinkOf(body); got != "think-1" {
		t.Fatalf("client's thinking = %q, want %q", got, "think-1")
	}
	if got := chatTextOf(body); got != "done" {
		t.Fatalf("client's text = %q, want %q", got, "done")
	}
}

// A passthrough reply whose every ask is cut ends with the error after
// streamRetries continuations, as streamTranslated does.
func TestPassthroughChatCutContinuesOnlySoLong(t *testing.T) {
	f := &cutChat{
		cuts: map[int][]string{
			0: {chatText("kimi-k3", "hel")},
			1: {chatText("kimi-k3", "hel")},
			2: {chatText("kimi-k3", "hel")},
		},
	}
	code, body := passthroughContinuationServer(t, "kimi-k3", f)
	if code != 200 {
		t.Fatalf("status = %d, want 200; body: %s", code, body)
	}
	if f.calls() != 1+streamRetries {
		t.Fatalf("calls = %d, want %d", f.calls(), 1+streamRetries)
	}
	if got := chatTextOf(body); got != "hel" {
		t.Fatalf("client's text = %q, want %q", got, "hel")
	}
	if !strings.Contains(body, `"error"`) || !strings.HasSuffix(body, "data: [DONE]\n\n") {
		t.Fatalf("the exhausted continuation didn't end cleanly with the error and [DONE]: %s", body)
	}
}

// A model whose upstream doesn't go on from a prefill ends with the error,
// as it did: nothing outside prefillHow's modes is continued.
func TestPassthroughChatCutEndsWhereNoPrefill(t *testing.T) {
	f := &cutChat{
		cuts:  map[int][]string{0: {chatText("glm-5.3", "half a rep")}},
		whole: []string{chatText("glm-5.3", "ly")},
	}
	code, body := passthroughContinuationServer(t, "glm-5.3", f)
	if code != 200 {
		t.Fatalf("status = %d, want 200; body: %s", code, body)
	}
	if f.calls() != 1 {
		t.Fatalf("a reply the upstream can't go on from was asked again: %d calls", f.calls())
	}
	if !strings.Contains(body, `"error"`) || !strings.Contains(body, "connection lost mid-reply") {
		t.Fatalf("the cut wasn't told as the error it is: %s", body)
	}
}

// A reply a tool call of has begun can't be prefilled and go on: it ends
// with the error in the stream, as it used to.
func TestPassthroughChatCutAfterToolCallEnds(t *testing.T) {
	f := &cutChat{
		cuts: map[int][]string{0: {
			chatText("deepseek-chat", "hel"),
			`{"id":"c1","model":"deepseek-chat","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"ci"}}]}}]}`,
		}},
	}
	code, body := passthroughContinuationServer(t, "deepseek-chat", f)
	if code != 200 {
		t.Fatalf("status = %d, want 200; body: %s", code, body)
	}
	if f.calls() != 1 {
		t.Fatalf("a reply with a tool call begun was asked again: %d calls", f.calls())
	}
	if !strings.Contains(body, `"error"`) {
		t.Fatalf("no error event in the stream: %s", body)
	}
}

// writeNamedSSE writes Anthropic-style named SSE frames ("event: <type>\ndata: <json>\n\n"),
// severing the connection mid-stream when cut is true.
func writeNamedSSE(w http.ResponseWriter, events [][2]string, cut bool) {
	w.Header().Set("Content-Type", "text/event-stream")
	var sb strings.Builder
	for _, ev := range events {
		sb.WriteString("event: " + ev[0] + "\ndata: " + ev[1] + "\n\n")
	}
	if !cut {
		io.WriteString(w, sb.String())
		return
	}
	hj := w.(http.Hijacker)
	conn, buf, err := hj.Hijack()
	if err != nil {
		panic(err)
	}
	defer conn.Close()
	io.WriteString(buf, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 999999\r\n\r\n")
	io.WriteString(buf, sb.String())
	buf.Flush()
}

// An Anthropic Messages stream cut mid-reply closes the open block, asks
// again with trailing whitespace trimmed and any signed thinking kept, drops
// the second try's message_start, fresh thinking and echoed text, numbers
// the new content block after those already sent, and bills both prompts in
// the ledger.
func TestPassthroughMessagesCutGoesOn(t *testing.T) {
	fastContinuationPause(t)
	fresh(t)
	var mu sync.Mutex
	var bodies []map[string]any
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		var body map[string]any
		json.Unmarshal(b, &body)
		mu.Lock()
		call := len(bodies)
		bodies = append(bodies, body)
		mu.Unlock()
		if call == 0 {
			writeNamedSSE(w, [][2]string{
				{"message_start", anthStart("m", 7)},
				{"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`},
				{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"think-1"}}`},
				{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-1"}}`},
				{"content_block_stop", `{"type":"content_block_stop","index":0}`},
				{"content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`},
				{"content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello wor\n"}}`},
			}, true)
			return
		}
		writeNamedSSE(w, [][2]string{
			{"message_start", anthStart("m", 11)},
			{"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`},
			{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"think-2"}}`},
			{"content_block_stop", `{"type":"content_block_stop","index":0}`},
			{"content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}`},
			{"content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello wor"}}`},
			{"content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"ld!"}}`},
			{"content_block_stop", `{"type":"content_block_stop","index":1}`},
			{"message_delta", anthStop(4)},
			{"message_stop", `{"type":"message_stop"}`},
		}, false)
	}))
	t.Cleanup(up.Close)
	p := provider.Provider{ID: "up", Name: "UP", Key: "k", Models: []string{"m"}, Anthropic: up.URL}
	if err := provider.Save(p); err != nil {
		t.Fatal(err)
	}
	code, body := post(t, "/v1/messages", `{"model":"up/m","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	if code != 200 {
		t.Fatalf("status = %d, want 200; body: %s", code, body)
	}
	mu.Lock()
	nCalls := len(bodies)
	var second map[string]any
	if nCalls > 1 {
		second = bodies[1]
	}
	mu.Unlock()
	if nCalls != 2 {
		t.Fatalf("calls = %d, want 2", nCalls)
	}
	msgs, _ := second["messages"].([]any)
	last, _ := msgs[len(msgs)-1].(map[string]any)
	content, _ := last["content"].([]any)
	if last["role"] != "assistant" || len(content) != 2 {
		t.Fatalf("second ask's assistant prefill = %v, want signed thinking + trimmed text", last)
	}
	tb, _ := content[0].(map[string]any)
	tx, _ := content[1].(map[string]any)
	if tb["type"] != "thinking" || tb["thinking"] != "think-1" || tb["signature"] != "sig-1" || tx["text"] != "Hello wor" {
		t.Fatalf("second ask's blocks = %v", content)
	}
	if starts, stops, errs := messageStops(body); starts != 1 || stops != 1 || errs != 0 {
		t.Fatalf("starts %d, stops %d, errors %d, want 1/1/0:\n%s", starts, stops, errs, body)
	}
	if got := thinkOf(body); got != "think-1" {
		t.Fatalf("client's thinking = %q, want %q", got, "think-1")
	}
	if got := textOf(body); got != "Hello wor\nld!" {
		t.Fatalf("client's text = %q, want %q", got, "Hello wor\nld!")
	}
	// every content block started on the wire is stopped in sequential order: 0, 1, 2
	var started, stopped []int
	for _, ev := range events(body) {
		switch ev["type"] {
		case "content_block_start":
			started = append(started, int(ev["index"].(float64)))
		case "content_block_stop":
			stopped = append(stopped, int(ev["index"].(float64)))
		}
	}
	if len(started) != 3 || len(stopped) != 3 || started[0] != 0 || started[1] != 1 || started[2] != 2 ||
		stopped[0] != 0 || stopped[1] != 1 || stopped[2] != 2 {
		t.Fatalf("block framing started=%v stopped=%v, want [0 1 2] for both:\n%s", started, stopped, body)
	}
	if r := usage.Load(time.Time{}); len(r) != 1 || r[0].Input != 18 || r[0].Output != 4 {
		t.Fatalf("ledger %+v, want both prompts billed (7+11=18) and output 4", r)
	}
}

// magpie's own passthrough continuation, refused by a model that takes no
// prefill (#1447), ends with what cut the stream — never with a "Continue."
// user turn spliced in, nor with the refusal of an ask the client never made
// — and remembers the refusal so the next cut on that model isn't asked to
// go on (TestStreamCutOnNoPrefillModel's passthrough twin, on both Messages
// and Chat).
func TestPassthroughCutOnNoPrefillModel(t *testing.T) {
	t.Run("Anthropic", func(t *testing.T) {
		fastContinuationPause(t)
		f := &noPrefill{proto: provider.Anthropic, refuse: openCodeGoPrefillRefusal, cut: true}
		post := prefillServer(t, f)
		ask := `{"model":"up/m","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}`
		code, body := post("/v1/messages", ask)
		if code != 200 || f.calls() != 2 {
			t.Fatalf("status %d, calls %d, want 200 and 2 calls: %s", code, f.calls(), body)
		}
		if got := textOf(body); got != "hel" {
			t.Fatalf("client's text = %q, want %q", got, "hel")
		}
		if _, _, errs := messageStops(body); errs != 1 || strings.Contains(body, "prefill") {
			t.Fatalf("the stream didn't end with what cut it: %s", body)
		}
		f.cut, f.bodies = true, nil
		post("/v1/messages", ask)
		if f.calls() != 1 {
			t.Fatalf("calls = %d: a model that refused the prefill was asked to go on again", f.calls())
		}
	})
	t.Run("Chat", func(t *testing.T) {
		fastContinuationPause(t)
		fresh(t)
		var mu sync.Mutex
		var bodies []map[string]any
		up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			b, _ := io.ReadAll(r.Body)
			var body map[string]any
			json.Unmarshal(b, &body)
			mu.Lock()
			bodies = append(bodies, body)
			mu.Unlock()
			msgs, _ := body["messages"].([]any)
			last, _ := msgs[len(msgs)-1].(map[string]any)
			if last["role"] == "assistant" {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(400)
				io.WriteString(w, volcenginePrefillRefusal)
				return
			}
			writeStream(w, []string{chatText("deepseek-chat", "hel")}, true, "")
		}))
		t.Cleanup(up.Close)
		s := New()
		srv := httptest.NewServer(s.Handler())
		t.Cleanup(srv.Close)
		p := provider.Provider{ID: "up", Name: "UP", Key: "k", Models: []string{"deepseek-chat"}, Chat: up.URL + "/v1"}
		if err := provider.Save(p); err != nil {
			t.Fatal(err)
		}
		ask := `{"model":"up/deepseek-chat","stream":true,"messages":[{"role":"user","content":"hi"}]}`
		res, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(ask))
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(res.Body)
		res.Body.Close()
		body := string(b)
		mu.Lock()
		n1 := len(bodies)
		bodies = nil
		mu.Unlock()
		if res.StatusCode != 200 || n1 != 2 {
			t.Fatalf("status %d, calls %d, want 200 and 2 calls (never a third with Continue.): %s", res.StatusCode, n1, body)
		}
		if got := chatTextOf(body); got != "hel" {
			t.Fatalf("client's text = %q, want %q", got, "hel")
		}
		if strings.Contains(body, "prefill") || !strings.Contains(body, "connection lost mid-reply") || !strings.HasSuffix(body, "data: [DONE]\n\n") {
			t.Fatalf("the stream didn't end cleanly with what cut it: %s", body)
		}
		res2, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(ask))
		if err != nil {
			t.Fatal(err)
		}
		io.ReadAll(res2.Body)
		res2.Body.Close()
		mu.Lock()
		n2 := len(bodies)
		mu.Unlock()
		if n2 != 1 {
			t.Fatalf("calls = %d on next cut: prefill refusal wasn't remembered", n2)
		}
	})
}

// A Chat stream that already delivered finish_reason before the connection
// severed prior to [DONE] is never continued: continuing past finish_reason
// would emit a second generation and a second finish_reason to the client.
func TestPassthroughChatCutAfterFinishReasonEnds(t *testing.T) {
	f := &cutChat{
		cuts: map[int][]string{0: {
			chatText("deepseek-chat", "hel"),
			chatStop("deepseek-chat"),
		}},
		whole: []string{chatText("deepseek-chat", "lo"), chatStop("deepseek-chat")},
	}
	code, body := passthroughContinuationServer(t, "deepseek-chat", f)
	if code != 200 {
		t.Fatalf("status = %d, want 200; body: %s", code, body)
	}
	if f.calls() != 1 {
		t.Fatalf("a reply cut after finish_reason was asked again: %d calls", f.calls())
	}
	if strings.Count(body, `"finish_reason":"stop"`) != 1 {
		t.Fatalf("expected exactly one finish_reason: %s", body)
	}
	if got := chatTextOf(body); got != "hel" {
		t.Fatalf("client's text = %q, want %q", got, "hel")
	}
}

// An Anthropic Messages stream that already delivered message_delta with a
// stop_reason before closing prior to message_stop is never continued: doing
// so would emit content blocks and a second message_delta after the first.
func TestPassthroughMessagesCutAfterMessageDeltaEnds(t *testing.T) {
	fastContinuationPause(t)
	fresh(t)
	var mu sync.Mutex
	var calls int
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.ReadAll(r.Body)
		mu.Lock()
		calls++
		mu.Unlock()
		writeNamedSSE(w, [][2]string{
			{"message_start", anthStart("m", 7)},
			{"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`},
			{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hel"}}`},
			{"content_block_stop", `{"type":"content_block_stop","index":0}`},
			{"message_delta", anthStop(2)},
		}, true)
	}))
	t.Cleanup(up.Close)
	if err := provider.Save(provider.Provider{ID: "up", Name: "UP", Key: "k", Models: []string{"m"}, Anthropic: up.URL}); err != nil {
		t.Fatal(err)
	}
	code, body := post(t, "/v1/messages", `{"model":"up/m","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	if code != 200 {
		t.Fatalf("status = %d, want 200; body: %s", code, body)
	}
	mu.Lock()
	n := calls
	mu.Unlock()
	if n != 1 {
		t.Fatalf("a Messages reply cut after message_delta was asked again: %d calls", n)
	}
	if got := textOf(body); got != "hel" {
		t.Fatalf("client's text = %q, want %q", got, "hel")
	}
}

// A continuation whose entire new text happens to be a strict prefix of the
// prefill ("He" after "Hello") is flushed before the block/stream closes,
// never swallowed as an incomplete echo.
func TestPassthroughContinuationShortPrefixNotLost(t *testing.T) {
	t.Run("Chat", func(t *testing.T) {
		f := &cutChat{
			cuts:  map[int][]string{0: {chatText("kimi-k3", "Hello")}},
			whole: []string{chatText("kimi-k3", "He"), chatStop("kimi-k3")},
		}
		code, body := passthroughContinuationServer(t, "kimi-k3", f)
		if code != 200 || f.calls() != 2 {
			t.Fatalf("status=%d calls=%d body=%s", code, f.calls(), body)
		}
		if got := chatTextOf(body); got != "HelloHe" {
			t.Fatalf("client's text = %q, want %q", got, "HelloHe")
		}
	})
	t.Run("Anthropic", func(t *testing.T) {
		fastContinuationPause(t)
		fresh(t)
		var mu sync.Mutex
		var calls int
		up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.ReadAll(r.Body)
			mu.Lock()
			c := calls
			calls++
			mu.Unlock()
			if c == 0 {
				writeNamedSSE(w, [][2]string{
					{"message_start", anthStart("m", 7)},
					{"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`},
					{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}`},
				}, true)
				return
			}
			writeNamedSSE(w, [][2]string{
				{"message_start", anthStart("m", 9)},
				{"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`},
				{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"He"}}`},
				{"content_block_stop", `{"type":"content_block_stop","index":0}`},
				{"message_delta", anthStop(2)},
				{"message_stop", `{"type":"message_stop"}`},
			}, false)
		}))
		t.Cleanup(up.Close)
		if err := provider.Save(provider.Provider{ID: "up", Name: "UP", Key: "k", Models: []string{"m"}, Anthropic: up.URL}); err != nil {
			t.Fatal(err)
		}
		code, body := post(t, "/v1/messages", `{"model":"up/m","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}`)
		if code != 200 {
			t.Fatalf("status = %d, want 200; body: %s", code, body)
		}
		if got := textOf(body); got != "HelloHe" {
			t.Fatalf("client's text = %q, want %q", got, "HelloHe")
		}
	})
}

// When the client's own request already ended with an assistant prefill, a
// cut reply merges the continuation into that assistant message instead of
// appending a second consecutive assistant message.
func TestPassthroughCutMergesClientPrefill(t *testing.T) {
	t.Run("Anthropic", func(t *testing.T) {
		fastContinuationPause(t)
		fresh(t)
		var mu sync.Mutex
		var bodies []map[string]any
		up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			b, _ := io.ReadAll(r.Body)
			var m map[string]any
			json.Unmarshal(b, &m)
			mu.Lock()
			c := len(bodies)
			bodies = append(bodies, m)
			mu.Unlock()
			if c == 0 {
				writeNamedSSE(w, [][2]string{
					{"message_start", anthStart("m", 7)},
					{"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`},
					{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"42 "}}`},
				}, true)
				return
			}
			writeNamedSSE(w, [][2]string{
				{"message_start", anthStart("m", 10)},
				{"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`},
				{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"is the answer"}}`},
				{"content_block_stop", `{"type":"content_block_stop","index":0}`},
				{"message_delta", anthStop(3)},
				{"message_stop", `{"type":"message_stop"}`},
			}, false)
		}))
		t.Cleanup(up.Close)
		if err := provider.Save(provider.Provider{ID: "up", Name: "UP", Key: "k", Models: []string{"m"}, Anthropic: up.URL}); err != nil {
			t.Fatal(err)
		}
		code, body := post(t, "/v1/messages", `{"model":"up/m","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"Answer: "}]}`)
		if code != 200 {
			t.Fatalf("status = %d, want 200; body: %s", code, body)
		}
		mu.Lock()
		n := len(bodies)
		var second map[string]any
		if n > 1 {
			second = bodies[1]
		}
		mu.Unlock()
		if n != 2 {
			t.Fatalf("calls = %d, want 2", n)
		}
		msgs, _ := second["messages"].([]any)
		if len(msgs) != 2 {
			t.Fatalf("second ask sent %d messages (consecutive assistants?): %v", len(msgs), msgs)
		}
		last, _ := msgs[1].(map[string]any)
		blocks, _ := last["content"].([]any)
		tb, _ := blocks[0].(map[string]any)
		if last["role"] != "assistant" || tb["text"] != "Answer: 42" {
			t.Fatalf("merged assistant prefill = %v, want 'Answer: 42'", last)
		}
		if got := textOf(body); got != "42 is the answer" {
			t.Fatalf("client's text = %q, want %q", got, "42 is the answer")
		}
	})
	t.Run("Chat", func(t *testing.T) {
		fastContinuationPause(t)
		fresh(t)
		f := &cutChat{
			cuts:  map[int][]string{0: {chatText("deepseek-chat", "42 ")}},
			whole: []string{chatText("deepseek-chat", "done"), chatStop("deepseek-chat")},
		}
		up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { f.serve(t, w, r) }))
		t.Cleanup(up.Close)
		if err := provider.Save(provider.Provider{ID: "up", Name: "UP", Key: "k", Models: []string{"deepseek-chat"}, Chat: up.URL + "/v1"}); err != nil {
			t.Fatal(err)
		}
		code, body := post(t, "/v1/chat/completions", `{"model":"up/deepseek-chat","stream":true,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"Answer: ","prefix":true}]}`)
		if code != 200 || f.calls() != 2 {
			t.Fatalf("status=%d calls=%d body=%s", code, f.calls(), body)
		}
		f.mu.Lock()
		second := f.bodies[1]
		f.mu.Unlock()
		msgs, _ := second["messages"].([]any)
		if len(msgs) != 2 {
			t.Fatalf("second ask sent %d messages (consecutive assistants?): %v", len(msgs), msgs)
		}
		last, _ := msgs[1].(map[string]any)
		if last["role"] != "assistant" || last["content"] != "Answer: 42" || last["prefix"] != true {
			t.Fatalf("merged Chat assistant prefill = %v, want content 'Answer: 42' + prefix:true", last)
		}
	})
}

// When a reply with offered tools cuts while textCallTidy holds a partial
// <tool_call> tag, the partial tag is NOT flushed to the client before
// continuing: the second ask prefills only the text before the tag and turns
// the resumed complete tag into a native tool call.
func TestPassthroughChatCutMidTextCallContinues(t *testing.T) {
	fastContinuationPause(t)
	fresh(t)
	f := &cutChat{
		cuts: map[int][]string{0: {
			chatText("kimi-k3", "Checking.\n"),
			chatText("kimi-k3", `<tool_call>{"name":"get_weather"`),
		}},
		whole: []string{
			chatText("kimi-k3", `<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>`),
			chatStop("kimi-k3"),
		},
	}
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { f.serve(t, w, r) }))
	t.Cleanup(up.Close)
	if err := provider.Save(provider.Provider{ID: "up", Name: "UP", Key: "k", Models: []string{"kimi-k3"}, Chat: up.URL + "/v1"}); err != nil {
		t.Fatal(err)
	}
	ask := `{"model":"up/kimi-k3","stream":true,"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"weather?"}]}`
	code, body := post(t, "/v1/chat/completions", ask)
	if code != 200 || f.calls() != 2 {
		t.Fatalf("status=%d calls=%d body=%s", code, f.calls(), body)
	}
	m := f.lastAssistant(t, 1)
	if m == nil || m["content"] != "Checking." || strings.Contains(m["content"].(string), "<tool_call>") {
		t.Fatalf("second ask prefill leaked held partial tool_call: %v", m)
	}
	if got := chatTextOf(body); got != "Checking.\n" {
		t.Fatalf("client's text = %q, want %q (no raw <tool_call>)", got, "Checking.\n")
	}
	if !strings.Contains(body, `"tool_calls"`) || !strings.Contains(body, `"get_weather"`) {
		t.Fatalf("resumed text call was not turned into a native tool_call: %s", body)
	}
}

// A resumed Anthropic Messages stream with interleaved thinking (a text
// block, then a skipped thinking block, then another text block) numbers
// every emitted block sequentially without collisions.
func TestPassthroughMessagesCutInterleavedThinkingIndex(t *testing.T) {
	fastContinuationPause(t)
	fresh(t)
	var mu sync.Mutex
	var calls int
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.ReadAll(r.Body)
		mu.Lock()
		c := calls
		calls++
		mu.Unlock()
		if c == 0 {
			writeNamedSSE(w, [][2]string{
				{"message_start", anthStart("m", 5)},
				{"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`},
				{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"part1 "}}`},
			}, true)
			return
		}
		writeNamedSSE(w, [][2]string{
			{"message_start", anthStart("m", 8)},
			{"content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`},
			{"content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"part2 "}}`},
			{"content_block_stop", `{"type":"content_block_stop","index":0}`},
			{"content_block_start", `{"type":"content_block_start","index":1,"content_block":{"type":"thinking","thinking":"","signature":""}}`},
			{"content_block_delta", `{"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":"interleaved"}}`},
			{"content_block_stop", `{"type":"content_block_stop","index":1}`},
			{"content_block_start", `{"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}`},
			{"content_block_delta", `{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"part3"}}`},
			{"content_block_stop", `{"type":"content_block_stop","index":2}`},
			{"message_delta", anthStop(3)},
			{"message_stop", `{"type":"message_stop"}`},
		}, false)
	}))
	t.Cleanup(up.Close)
	if err := provider.Save(provider.Provider{ID: "up", Name: "UP", Key: "k", Models: []string{"m"}, Anthropic: up.URL}); err != nil {
		t.Fatal(err)
	}
	code, body := post(t, "/v1/messages", `{"model":"up/m","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	if code != 200 {
		t.Fatalf("status = %d, want 200; body: %s", code, body)
	}
	if got := textOf(body); got != "part1 part2 part3" {
		t.Fatalf("client's text = %q, want %q", got, "part1 part2 part3")
	}
	if got := thinkOf(body); got != "" {
		t.Fatalf("resumed interleaved thinking leaked to client: %q", got)
	}
	var started, stopped []int
	for _, ev := range events(body) {
		switch ev["type"] {
		case "content_block_start":
			started = append(started, int(ev["index"].(float64)))
		case "content_block_stop":
			stopped = append(stopped, int(ev["index"].(float64)))
		}
	}
	if len(started) != 3 || len(stopped) != 3 ||
		started[0] != 0 || started[1] != 1 || started[2] != 2 ||
		stopped[0] != 0 || stopped[1] != 1 || stopped[2] != 2 {
		t.Fatalf("block framing started=%v stopped=%v, want [0 1 2] for both:\n%s", started, stopped, body)
	}
}

// Many OpenAI-compatible Chat APIs include "tool_calls": null or
// "function_call": null on ordinary text chunks; those null fields are not
// a begun tool call and must not disable continuation.
func TestPassthroughChatCutNullToolCallsContinues(t *testing.T) {
	f := &cutChat{
		cuts: map[int][]string{0: {
			`{"id":"c1","object":"chat.completion.chunk","model":"deepseek-chat","choices":[{"index":0,"delta":{"content":"Hello ","tool_calls":null,"function_call":null},"finish_reason":null}]}`,
		}},
		whole: []string{chatText("deepseek-chat", "world!"), chatStop("deepseek-chat")},
	}
	code, body := passthroughContinuationServer(t, "deepseek-chat", f)
	if code != 200 || f.calls() != 2 {
		t.Fatalf("status=%d calls=%d, want 200 and 2; body: %s", code, f.calls(), body)
	}
	if got := chatTextOf(body); got != "Hello world!" {
		t.Fatalf("client's text = %q, want %q", got, "Hello world!")
	}
}
