package gateway

// A same-API reply — the client's and the upstream's protocol the same, so
// passthrough relays it byte for byte — whose stream the upstream cut off
// mid-way is asked of the same conversation again, with what the client
// already has of the reply sent back for the model to go on from: the
// continuation a translated reply gets (continuation.go), on the one path
// that lacked it. Only where the upstream goes on from a prefill
// (prefillHow): an Anthropic Messages upstream natively, a Chat one in its
// vendor's own prefill mode. Elsewhere the cut ends the reply with the
// error in the client's own protocol, as it did.

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/tidwall/gjson"

	"github.com/yetone/magpie/internal/provider"
)

// passCont is what of a passthrough reply the client already has, so a cut
// reply's next try asks the model to go on from there and only what is new
// goes to the client.
type passCont struct {
	proto       provider.Protocol
	mode        string // prefillHow: how the upstream goes on from a prefill
	think       strings.Builder
	text        strings.Builder
	curThink    strings.Builder
	sig         strings.Builder
	curThinkIdx int              // Anthropic: upstream block index of the active thinking block, -1 for none
	curTextIdx  int              // Anthropic: client block index of the active resumed text block, -1 for none
	signed      []map[string]any // Anthropic: signed or redacted thinking blocks before text
	tools       bool             // a tool call was begun: the reply can't go on
	stopped     bool             // a terminal finish_reason, stop_reason or refusal went out: never continue past it
	resume      bool             // this try is a continuation
	canRetry    bool             // another continuation try remains if this one cuts
	echo        string           // the text it was prefilled with: a full echo of it is dropped
	seen        string           // what of a possible echo has come

	evLine    []byte       // SSE header lines (event:, id:, retry:) waiting on their data: line
	dropBlank bool         // drop the blank line ending an event that was dropped
	blocks    int          // Anthropic: next client content block index
	idxMap    map[int]int  // Anthropic: this try's upstream block index -> client block index
	open      map[int]bool // Anthropic: client block indices begun and not yet stopped
	skip      map[int]bool // Anthropic: this try's upstream block indices dropped

	cut               bool
	cutMsg            string
	cutDone           bool // Chat: the stream was severed, so a final error ends on [DONE]
	prefillTurnedAway bool
}

// possible says whether the reply can go on: the client has thinking or
// prefillable text of it, no tool call was begun, and no terminal finish
// or refusal has been sent (continuation.possible).
func (c *passCont) possible() bool {
	return !c.tools && !c.stopped && (c.think.Len() > 0 || c.prefillText() != "")
}

// beginTry resets per-try framing state before passthroughOnce runs.
func (c *passCont) beginTry(canRetry bool) {
	c.canRetry = canRetry
	c.cut = false
	c.prefillTurnedAway = false
	c.evLine = nil
	c.dropBlank = false
	c.idxMap = nil
	c.skip = nil
	c.curThinkIdx = -1
	c.curTextIdx = -1
}

// dropPending discards any SSE header lines whose data never arrived before
// a cut.
func (c *passCont) dropPending() {
	c.evLine = nil
	c.dropBlank = false
}

// flush emits any buffered non-data SSE header lines when a whole reply ends.
func (c *passCont) flush() []byte {
	b := c.evLine
	c.evLine = nil
	c.dropBlank = false
	return b
}

// flushEcho drains a partial prefix held by unecho when the block or stream
// ends before a full echo could complete: it is new text, never a full echo.
func (c *passCont) flushEcho() string {
	s := c.seen
	c.seen, c.echo = "", ""
	if s != "" {
		c.text.WriteString(s)
	}
	return s
}

// flushEchoEvent renders any partial echo prefix held by unecho as an SSE
// event in c.proto so it precedes a block stop, tool call or stream end.
func (c *passCont) flushEchoEvent() []byte {
	s := c.flushEcho()
	if s == "" {
		return nil
	}
	enc, err := json.Marshal(s)
	if err != nil {
		return nil
	}
	if c.proto == provider.Anthropic {
		idx := c.curTextIdx
		if idx < 0 {
			idx = max(c.blocks-1, 0)
		}
		return fmt.Appendf(nil, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":%d,\"delta\":{\"type\":\"text_delta\",\"text\":%s}}\n\n", idx, enc)
	}
	return fmt.Appendf(nil, "data: {\"choices\":[{\"delta\":{\"content\":%s},\"index\":0}],\"object\":\"chat.completion.chunk\"}\n\n", enc)
}

// closeOpen closes any Anthropic content blocks the cut try left open, so
// the continuation's blocks follow cleanly in the same Messages stream.
func (c *passCont) closeOpen(w http.ResponseWriter) {
	if c.proto != provider.Anthropic || len(c.open) == 0 {
		return
	}
	open := make([]int, 0, len(c.open))
	for i := range c.open {
		open = append(open, i)
	}
	slices.Sort(open)
	for _, i := range open {
		w.Write(fmt.Appendf(nil, "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n", i))
	}
	c.open = nil
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
}

// prefillText is the reply's text as the prefill carries it: trailing
// whitespace trimmed, which an Anthropic upstream turns the whole request
// away for (continuation.go, prefillText).
func (c *passCont) prefillText() string {
	return strings.TrimRightFunc(c.text.String(), unicode.IsSpace)
}

// client is b as the client gets it: what a continuation says again is
// dropped (its thinking, an Anthropic stream's second message_start, and a
// full echo of the text it was prefilled with), Anthropic block indices are
// numbered after earlier tries', and what goes out is journaled for a next
// try to go on from.
func (c *passCont) client(b []byte) []byte {
	var out bytes.Buffer
	for len(b) > 0 {
		i := bytes.IndexByte(b, '\n')
		var line []byte
		if i < 0 {
			line, b = b, nil
		} else {
			line, b = b[:i+1], b[i+1:]
		}
		out.Write(c.line(line))
	}
	return out.Bytes()
}

// line processes one SSE line of the reply.
func (c *passCont) line(line []byte) []byte {
	trimmed := bytes.TrimRight(line, "\r\n")
	if len(trimmed) == 0 {
		if len(c.evLine) > 0 {
			ev := append(c.evLine, line...)
			c.evLine = nil
			return ev
		}
		if c.dropBlank {
			c.dropBlank = false
			return nil
		}
		return line
	}
	c.dropBlank = false
	if trimmed[0] == ':' {
		return line
	}
	if !bytes.HasPrefix(trimmed, []byte("data:")) {
		c.evLine = append(c.evLine, line...)
		return nil
	}
	evLine := c.evLine
	c.evLine = nil
	data := bytes.TrimSpace(trimmed[len("data:"):])
	if !json.Valid(data) {
		var pre []byte
		if c.resume && c.seen != "" && string(data) == "[DONE]" {
			pre = c.flushEchoEvent()
		}
		return append(append(pre, evLine...), line...)
	}
	var pre, out []byte
	if c.proto == provider.Anthropic {
		pre, out = c.anthropicData(line, data)
	} else {
		pre, out = c.chatData(line, data)
	}
	if out == nil {
		return pre
	}
	return append(append(pre, evLine...), out...)
}

// chatData journals a Chat chunk's reasoning and text, and on a continuation
// drops resumed reasoning and any full echo of what the client already has.
func (c *passCont) chatData(line, data []byte) (pre, out []byte) {
	if rawSays(json.RawMessage(gjson.GetBytes(data, "error").Raw)) {
		c.stopped = true
		if c.resume && c.seen != "" {
			pre = c.flushEchoEvent()
		}
		return pre, line
	}
	hasFinish := rawSays(json.RawMessage(gjson.GetBytes(data, "choices.0.finish_reason").Raw))
	hasRefusal := rawSays(json.RawMessage(gjson.GetBytes(data, "choices.0.delta.refusal").Raw))
	if hasFinish || hasRefusal {
		c.stopped = true
	}
	tc := gjson.GetBytes(data, "choices.0.delta.tool_calls")
	fc := gjson.GetBytes(data, "choices.0.delta.function_call")
	hasTools := tc.IsArray() && len(tc.Array()) > 0 || rawSays(json.RawMessage(fc.Raw))
	if hasTools {
		c.tools = true
	}
	rc := gjson.GetBytes(data, "choices.0.delta.reasoning_content")
	rs := gjson.GetBytes(data, "choices.0.delta.reasoning")
	rd := gjson.GetBytes(data, "choices.0.delta.reasoning_details")
	hasReasoning := rawSays(json.RawMessage(rc.Raw)) || rawSays(json.RawMessage(rs.Raw)) || rd.IsArray() && len(rd.Array()) > 0
	thinkStr := rc.String()
	if thinkStr == "" && rs.Type == gjson.String {
		thinkStr = rs.String()
	}
	content := gjson.GetBytes(data, "choices.0.delta.content")
	s := content.String()
	if !c.resume {
		if thinkStr != "" {
			c.think.WriteString(thinkStr)
		}
		if s != "" {
			c.text.WriteString(s)
		}
		return nil, line
	}
	hasUsage := rawSays(json.RawMessage(gjson.GetBytes(data, "usage").Raw))
	if s != "" {
		u := c.unecho(s)
		if u == "" && (hasFinish || hasRefusal || hasTools) && c.seen != "" {
			// the continuation ended or turned to a tool call with a partial
			// prefix of the prefill, which is new text rather than a full echo
			u = c.flushEcho()
		}
		if u == "" {
			if !hasFinish && !hasUsage && !hasTools && !hasRefusal {
				c.dropBlank = true
				return nil, nil
			}
			nd := setJSONString(data, "choices.0.delta.content", "")
			if hasReasoning {
				nd = stripChatDeltaReasoning(nd)
			}
			return nil, replaceLineData(line, nd)
		}
		c.text.WriteString(u)
		if u == s && !hasReasoning {
			return nil, line
		}
		nd := data
		if u != s {
			nd = setJSONString(nd, "choices.0.delta.content", u)
		}
		if hasReasoning {
			nd = stripChatDeltaReasoning(nd)
		}
		return nil, replaceLineData(line, nd)
	}
	if (hasFinish || hasRefusal || hasTools) && c.seen != "" {
		pre = c.flushEchoEvent()
	}
	if hasReasoning {
		if !hasFinish && !hasUsage && !hasTools && !hasRefusal {
			c.dropBlank = true
			return pre, nil
		}
		return pre, replaceLineData(line, stripChatDeltaReasoning(data))
	}
	return pre, line
}

// anthropicData journals a Messages stream's thinking and text, and on a
// continuation drops message_start, fresh thinking and any echoed text while
// numbering content blocks after those already sent.
func (c *passCont) anthropicData(line, data []byte) (pre, out []byte) {
	typ := gjson.GetBytes(data, "type").String()
	switch typ {
	case "message_start":
		if c.resume {
			c.dropBlank = true
			return nil, nil
		}
		return nil, line
	case "message_delta":
		if rawSays(json.RawMessage(gjson.GetBytes(data, "delta.stop_reason").Raw)) {
			c.stopped = true
		}
		if c.resume && c.seen != "" {
			pre = c.flushEchoEvent()
		}
		return pre, line
	case "message_stop", "error":
		c.stopped = true
		if c.resume && c.seen != "" {
			pre = c.flushEchoEvent()
		}
		return pre, line
	case "content_block_start":
		if c.resume && c.seen != "" {
			pre = c.flushEchoEvent()
		}
		cbType := gjson.GetBytes(data, "content_block.type").String()
		if cbType == "tool_use" || cbType == "server_tool_use" || cbType == "mcp_tool_use" {
			c.tools = true
		}
		idxRes := gjson.GetBytes(data, "index")
		idx := int(idxRes.Int())
		if c.resume && (cbType == "thinking" || cbType == "redacted_thinking") {
			if c.skip == nil {
				c.skip = map[int]bool{}
			}
			c.skip[idx] = true
			c.dropBlank = true
			return pre, nil
		}
		if !c.resume {
			switch cbType {
			case "redacted_thinking":
				var blk map[string]any
				if json.Unmarshal([]byte(gjson.GetBytes(data, "content_block").Raw), &blk) == nil && blk != nil {
					c.signed = append(c.signed, blk)
				}
				c.curThinkIdx = -1
				c.curThink.Reset()
				c.sig.Reset()
			case "thinking":
				c.curThinkIdx = idx
				c.curThink.Reset()
				c.sig.Reset()
				if s := gjson.GetBytes(data, "content_block.thinking").String(); s != "" {
					c.think.WriteString(s)
					c.curThink.WriteString(s)
				}
				if s := gjson.GetBytes(data, "content_block.signature").String(); s != "" {
					c.sig.WriteString(s)
				}
			default:
				c.curThinkIdx = -1
			}
		}
		outIdx := idx
		if c.resume {
			outIdx = c.blocks
		}
		c.blocks = max(c.blocks, outIdx+1)
		if c.idxMap == nil {
			c.idxMap = map[int]int{}
		}
		c.idxMap[idx] = outIdx
		if c.open == nil {
			c.open = map[int]bool{}
		}
		c.open[outIdx] = true
		nd := data
		changed := false
		if cbType == "text" {
			c.curTextIdx = outIdx
			if s := gjson.GetBytes(data, "content_block.text").String(); s != "" {
				if !c.resume {
					c.text.WriteString(s)
				} else {
					u := c.unecho(s)
					if u != "" {
						c.text.WriteString(u)
					}
					if u != s {
						nd = setJSONString(nd, "content_block.text", u)
						changed = true
					}
				}
			}
		}
		if idxRes.Exists() && outIdx != idx {
			nd = setJSONInt(nd, "index", outIdx)
			changed = true
		}
		if changed {
			return pre, replaceLineData(line, nd)
		}
		return pre, line
	case "content_block_delta":
		idxRes := gjson.GetBytes(data, "index")
		idx := int(idxRes.Int())
		if c.resume && c.skip[idx] {
			c.dropBlank = true
			return nil, nil
		}
		nd := data
		changed := false
		switch gjson.GetBytes(data, "delta.type").String() {
		case "input_json_delta":
			c.tools = true
		case "thinking_delta":
			if c.resume {
				c.dropBlank = true
				return nil, nil
			}
			s := gjson.GetBytes(data, "delta.thinking").String()
			c.think.WriteString(s)
			if idx == c.curThinkIdx {
				c.curThink.WriteString(s)
			}
		case "signature_delta":
			if c.resume {
				c.dropBlank = true
				return nil, nil
			}
			if idx == c.curThinkIdx {
				c.sig.WriteString(gjson.GetBytes(data, "delta.signature").String())
			}
		case "text_delta":
			if s := gjson.GetBytes(data, "delta.text").String(); s != "" {
				if !c.resume {
					c.text.WriteString(s)
				} else {
					u := c.unecho(s)
					if u == "" {
						c.dropBlank = true
						return nil, nil
					}
					c.text.WriteString(u)
					if u != s {
						nd = setJSONString(nd, "delta.text", u)
						changed = true
					}
				}
			}
		}
		outIdx, ok := c.idxMap[idx]
		if !ok {
			outIdx = idx
		}
		if idxRes.Exists() && outIdx != idx {
			nd = setJSONInt(nd, "index", outIdx)
			changed = true
		}
		if changed {
			return nil, replaceLineData(line, nd)
		}
		return nil, line
	case "content_block_stop":
		idxRes := gjson.GetBytes(data, "index")
		idx := int(idxRes.Int())
		if c.resume && c.skip[idx] {
			c.dropBlank = true
			return nil, nil
		}
		if !c.resume && idx == c.curThinkIdx {
			if c.sig.Len() > 0 {
				c.signed = append(c.signed, map[string]any{
					"type":      "thinking",
					"thinking":  c.curThink.String(),
					"signature": c.sig.String(),
				})
			}
			c.curThinkIdx = -1
			c.curThink.Reset()
			c.sig.Reset()
		}
		outIdx, ok := c.idxMap[idx]
		if !ok {
			outIdx = idx
		}
		if c.resume && c.seen != "" && outIdx == c.curTextIdx {
			pre = c.flushEchoEvent()
		}
		delete(c.open, outIdx)
		if outIdx == c.curTextIdx {
			c.curTextIdx = -1
		}
		if idxRes.Exists() && outIdx != idx {
			return pre, replaceLineData(line, setJSONInt(data, "index", outIdx))
		}
		return pre, line
	}
	return nil, line
}

// setJSONString replaces the JSON value at path in data with v encoded as a
// JSON string, keeping the rest of data byte for byte.
func setJSONString(data []byte, path, v string) []byte {
	r := gjson.GetBytes(data, path)
	if !r.Exists() || r.Index <= 0 {
		return data
	}
	enc, err := json.Marshal(v)
	if err != nil {
		return data
	}
	out := make([]byte, 0, len(data)-len(r.Raw)+len(enc))
	out = append(out, data[:r.Index]...)
	out = append(out, enc...)
	return append(out, data[r.Index+len(r.Raw):]...)
}

// setJSONInt replaces the JSON value at path in data with v.
func setJSONInt(data []byte, path string, v int) []byte {
	r := gjson.GetBytes(data, path)
	if !r.Exists() || r.Index <= 0 {
		return data
	}
	enc := strconv.Itoa(v)
	out := make([]byte, 0, len(data)-len(r.Raw)+len(enc))
	out = append(out, data[:r.Index]...)
	out = append(out, enc...)
	return append(out, data[r.Index+len(r.Raw):]...)
}

// stripChatDeltaReasoning drops reasoning fields from choices[0].delta on a
// combined chunk whose content or finish_reason still goes to the client.
func stripChatDeltaReasoning(data []byte) []byte {
	var m map[string]any
	if json.Unmarshal(data, &m) != nil {
		return data
	}
	cs, _ := m["choices"].([]any)
	for _, elem := range cs {
		ch, _ := elem.(map[string]any)
		if d, _ := ch["delta"].(map[string]any); d != nil {
			delete(d, "reasoning_content")
			delete(d, "reasoning")
			delete(d, "reasoning_details")
		}
	}
	out, err := json.Marshal(m)
	if err != nil {
		return data
	}
	return out
}

// replaceLineData is line, an SSE data: line, with data as its JSON payload
// and its line ending kept.
func replaceLineData(line, data []byte) []byte {
	end := "\n"
	if bytes.HasSuffix(line, []byte("\r\n")) {
		end = "\r\n"
	}
	out := make([]byte, 0, len("data: ")+len(data)+len(end))
	out = append(out, "data: "...)
	out = append(out, data...)
	return append(out, end...)
}

// unecho drops a continuation's full echo of the text it was prefilled
// with, holding what could still be one until it reads either way
// (continuation.go, unecho).
func (c *passCont) unecho(s string) string {
	if c.echo == "" {
		return s
	}
	c.seen += s
	if len(c.seen) < len(c.echo) && strings.HasPrefix(c.echo, c.seen) {
		return "" // could still be the echo
	}
	if strings.HasPrefix(c.seen, c.echo) {
		s = c.seen[len(c.echo):]
	} else {
		s = c.seen
	}
	c.seen, c.echo = "", ""
	return s
}

// request is body with what the client has of the reply sent back as the
// last message, for the model to go on from, in the shape the upstream's
// prefill mode takes (prefillHow; chat.go's and anthropic.go's builds write
// the same). When the client's request already ends with an assistant
// prefill, the continuation is merged into it rather than appending a second
// consecutive assistant message. On Anthropic, a reply cut while only
// thinking has nothing prefillable (unsigned thinking is turned away), so
// the original conversation is asked again as continuation.go does.
func (c *passCont) request(body []byte, p provider.Provider, model string) ([]byte, bool) {
	text := c.prefillText()
	think := c.think.String()
	if c.proto == provider.Anthropic && text == "" {
		if think == "" {
			return body, false
		}
		return body, true
	}
	if text == "" && think == "" {
		return body, false
	}
	var m map[string]any
	if json.Unmarshal(body, &m) != nil {
		return body, false
	}
	msgs, _ := m["messages"].([]any)
	msgs = slices.Clone(msgs)
	if c.proto == provider.Anthropic {
		if n := len(msgs); n > 0 {
			if last, ok := msgs[n-1].(map[string]any); ok && last["role"] == "assistant" {
				merged := maps.Clone(last)
				var blocks []any
				switch v := merged["content"].(type) {
				case string:
					if v != "" {
						blocks = append(blocks, map[string]any{"type": "text", "text": v})
					}
				case []any:
					blocks = slices.Clone(v)
				}
				if nb := len(blocks); nb > 0 {
					if tb, ok := blocks[nb-1].(map[string]any); ok && tb["type"] == "text" {
						prev, _ := tb["text"].(string)
						tb = maps.Clone(tb)
						tb["text"] = strings.TrimRightFunc(prev+c.text.String(), unicode.IsSpace)
						blocks[nb-1] = tb
						merged["content"] = blocks
						msgs[n-1] = merged
						m["messages"] = msgs
						out, err := json.Marshal(m)
						return out, err == nil
					}
				}
				blocks = append(blocks, map[string]any{"type": "text", "text": text})
				merged["content"] = blocks
				msgs[n-1] = merged
				m["messages"] = msgs
				out, err := json.Marshal(m)
				return out, err == nil
			}
		}
		var blocks []any
		for _, blk := range c.signed {
			blocks = append(blocks, blk)
		}
		if len(blocks) == 0 && think != "" && anthropicReplaysThinking(p.VendorHost(), model) {
			blocks = append(blocks, map[string]any{"type": "thinking", "thinking": think})
		}
		blocks = append(blocks, map[string]any{"type": "text", "text": text})
		m["messages"] = append(msgs, map[string]any{
			"role":    "assistant",
			"content": blocks,
		})
	} else {
		if c.mode != "prefix" && c.mode != "partial" {
			return body, false
		}
		if n := len(msgs); n > 0 {
			if last, ok := msgs[n-1].(map[string]any); ok && last["role"] == "assistant" &&
				last["tool_calls"] == nil && last["function_call"] == nil {
				merged := maps.Clone(last)
				if prev, ok := merged["content"].(string); ok {
					merged["content"] = strings.TrimRightFunc(prev+c.text.String(), unicode.IsSpace)
				} else if merged["content"] == nil {
					merged["content"] = text
				}
				merged[c.mode] = true
				if think != "" {
					prevThink, _ := merged["reasoning_content"].(string)
					merged["reasoning_content"] = prevThink + think
				}
				msgs[n-1] = merged
				m["messages"] = msgs
				out, err := json.Marshal(m)
				return out, err == nil
			}
		}
		turn := map[string]any{"role": "assistant", "content": text, c.mode: true}
		if think != "" {
			turn["reasoning_content"] = think
		}
		m["messages"] = append(msgs, turn)
	}
	out, err := json.Marshal(m)
	if err != nil {
		return body, false
	}
	return out, true
}

// newPassCont is what a reply of this request, if the upstream cuts it, can
// go on from: nil where there is nothing to ask again — a reply that isn't
// streamed, a provider that passes its errors to the client, a protocol that
// isn't continued, or a model that takes no prefill (prefillHow,
// prefillRefused).
func (s *Server) newPassCont(p provider.Provider, proto provider.Protocol, model string, body []byte) *passCont {
	if p.PassesErrors() || !streamOf(body) || proto != provider.Chat && proto != provider.Anthropic {
		return nil
	}
	if !s.fits(p.ID, prefillRefused(model), proto) {
		return nil
	}
	mode := prefillHow(p, proto, model)
	if mode == "" {
		return nil
	}
	return &passCont{proto: proto, mode: mode, curThinkIdx: -1, curTextIdx: -1}
}

// resumeWriter guards the client's open SSE stream during a continuation
// try: the 200 and headers were already sent on the first try, so a resumed
// stream writes its SSE bytes straight through while any non-SSE or error
// response (a 502 from forward, a 200 JSON body when stream:true was
// ignored) is held out of the SSE stream for passthrough to turn into a
// retry or a clean stream error event.
type resumeWriter struct {
	w        http.ResponseWriter
	h        http.Header
	status   int
	streamed bool
	errBody  bytes.Buffer
}

func (rw *resumeWriter) Header() http.Header { return rw.h }

func (rw *resumeWriter) WriteHeader(code int) {
	rw.status = code
	if code < 400 && strings.HasPrefix(rw.h.Get("Content-Type"), "text/event-stream") {
		rw.streamed = true
	}
}

func (rw *resumeWriter) Write(b []byte) (int, error) {
	if rw.status == 0 {
		rw.WriteHeader(http.StatusOK)
	}
	if rw.streamed {
		return rw.w.Write(b)
	}
	if rw.errBody.Len() < 1<<20 {
		rw.errBody.Write(b)
	}
	return len(b), nil
}

func (rw *resumeWriter) Flush() {
	if rw.streamed {
		if f, ok := rw.w.(http.Flusher); ok {
			f.Flush()
		}
	}
}

func (rw *resumeWriter) Unwrap() http.ResponseWriter { return rw.w }

// addPassthroughUsage merges a continuation try's token counts with earlier
// tries' (before) into u: the client's prompt stays the last try's, while
// earlier tries' prompts are billed in Deferred and their output added
// (Usage.after, #5115). Metadata (Served, RequestID, ErrType) from earlier
// tries is preserved when this try reports none.
func addPassthroughUsage(u *Usage, this, before Usage) {
	if this.prompt() > 0 {
		combined := this.after(before, false)
		combined.restart = true
		u.add(combined)
		return
	}
	if this.Output > 0 || this.Reasoning > 0 {
		this = this.plus(Usage{Output: before.Output, Reasoning: before.Reasoning}, false)
	}
	u.add(this)
}

// endPassthroughCut writes the terminal error event of a cut passthrough
// stream that can't go on.
func endPassthroughCut(w http.ResponseWriter, proto provider.Protocol, failed string, cutDone bool) {
	w.Write(streamFailure(proto, failed))
	if proto == provider.Chat && cutDone {
		w.Write([]byte("data: [DONE]\n\n"))
	}
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
}

// passthrough runs passthroughOnce, and asks the same conversation again
// when the upstream cut a reply the client has part of: only what is new
// goes to the client, and the tries are each billed (continuation.go's
// rules, on the passthrough path).
func (s *Server) passthrough(w http.ResponseWriter, r *http.Request, p provider.Provider, proto provider.Protocol, model string, body []byte, u *Usage) (int, string, bool) {
	cont := s.newPassCont(p, proto, model, body)
	if cont == nil {
		return s.passthroughOnce(w, r, p, proto, model, body, u, nil)
	}
	orig := body
	var before Usage
	for again := 0; ; again++ {
		cont.beginTry(again < streamRetries)
		var this Usage
		var rw *resumeWriter
		dst := w
		if cont.resume {
			rw = &resumeWriter{w: w, h: http.Header{}}
			dst = rw
		}
		status, msg, done := s.passthroughOnce(dst, r, p, proto, model, body, &this, cont)
		if !cont.resume {
			u.add(this)
			if !cont.cut {
				return status, msg, done
			}
		} else {
			addPassthroughUsage(u, this, before)
			if rw != nil && !rw.streamed {
				if status < 400 && msg == "" {
					status = 502
					msg = p.Name + " " + didNotStream + ": " + provider.APIError(rw.errBody.Bytes(), "unexpected reply")
				} else if rw.errBody.Len() > 0 {
					msg = provider.APIError(rw.errBody.Bytes(), msg)
				}
			}
			if !cont.cut && rw != nil && rw.streamed {
				if tail := cont.flushEchoEvent(); len(tail) > 0 {
					w.Write(tail)
					if f, ok := w.(http.Flusher); ok {
						f.Flush()
					}
				}
				return 200, msg, true
			}
		}
		canRetry := !cont.prefillTurnedAway &&
			status != http.StatusBadRequest && status != http.StatusUnprocessableEntity && status != http.StatusNotFound &&
			again < streamRetries && r.Context().Err() == nil && cont.possible()
		if canRetry {
			if next, ok := cont.request(orig, p, model); ok {
				before = before.plus(this, false)
				cont.closeOpen(w)
				cont.resume, cont.echo, cont.seen = true, cont.prefillText(), ""
				body = next
				io.WriteString(w, ": keepalive\n\n")
				if f, ok := w.(http.Flusher); ok {
					f.Flush()
				}
				select {
				case <-time.After(retryPause << again):
				case <-r.Context().Done():
				}
				if r.Context().Err() == nil {
					continue
				}
			}
		}
		if r.Context().Err() == nil && (cont.cut || rw != nil && !rw.streamed) {
			failed := msg
			if failed == "" || cont.prefillTurnedAway {
				failed = cmp.Or(cont.cutMsg, p.Name+": "+errEndedShort.Error())
			}
			cont.closeOpen(w)
			endPassthroughCut(w, proto, failed, cont.cutDone)
			return 200, failed, true
		}
		return 200, msg, true
	}
}
