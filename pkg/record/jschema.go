package record

import (
	"encoding/json"
	"fmt"
	"strings"
	"sync"

	"github.com/fastygo/llm-trainer/contracts"
)

const recordSchemaPath = "llm-trainer/v1/record.schema.json"

type schemaDoc struct {
	raw  map[string]any
	defs map[string]any
}

var (
	schemaOnce sync.Once
	schemaRoot *schemaDoc
	schemaErr  error
)

func loadRecordSchema() (*schemaDoc, error) {
	schemaOnce.Do(func() {
		raw, err := contracts.FS.ReadFile(recordSchemaPath)
		if err != nil {
			schemaErr = err
			return
		}
		var m map[string]any
		if err := json.Unmarshal(raw, &m); err != nil {
			schemaErr = err
			return
		}
		defs, _ := m["$defs"].(map[string]any)
		schemaRoot = &schemaDoc{raw: m, defs: defs}
	})
	return schemaRoot, schemaErr
}

// ValidateDocument checks instance against a Draft 2020-12 schema object from contracts.FS.
func ValidateDocument(schemaJSON []byte, instance any) error {
	var m map[string]any
	if err := json.Unmarshal(schemaJSON, &m); err != nil {
		return fmt.Errorf("invalid schema JSON: %w", err)
	}
	defs, _ := m["$defs"].(map[string]any)
	doc := &schemaDoc{raw: m, defs: defs}
	return applySchema(doc, m, instance, "$")
}

// ValidateAgainstSchema checks instance against the published llm-trainer/v1 JSON Schema.
func ValidateAgainstSchema(instance any) error {
	doc, err := loadRecordSchema()
	if err != nil {
		return err
	}
	obj, _ := instance.(map[string]any)
	typ, _ := obj["type"].(string)
	ref, ok := map[string]string{
		TypeConversation: "#/$defs/conversationRecord",
		TypeFeedback:     "#/$defs/feedbackRecord",
		TypeSFT:          "#/$defs/sftRecord",
		TypeDPO:          "#/$defs/dpoRecord",
		TypeRetrieval:    "#/$defs/retrievalRecord",
	}[typ]
	if !ok {
		return fmt.Errorf("type must be conversation, feedback, sft, dpo or retrieval (got %q)", typ)
	}
	resolved, err := doc.resolve(ref)
	if err != nil {
		return err
	}
	return applySchema(doc, resolved, instance, "$")
}

func applySchema(doc *schemaDoc, schema any, inst any, path string) error {
	switch s := schema.(type) {
	case bool:
		if !s {
			return fmt.Errorf("%s: schema is false", path)
		}
		return nil
	case map[string]any:
		if ref, ok := s["$ref"].(string); ok {
			resolved, err := doc.resolve(ref)
			if err != nil {
				return err
			}
			return applySchema(doc, resolved, inst, path)
		}
		if err := checkType(s, inst, path); err != nil {
			return err
		}
		if err := checkConstEnum(s, inst, path); err != nil {
			return err
		}
		if not, ok := s["not"]; ok {
			if applySchema(doc, not, inst, path) == nil {
				return fmt.Errorf("%s: value %v is forbidden", path, inst)
			}
		}
		if err := checkCombinators(doc, s, inst, path); err != nil {
			return err
		}
		if err := checkObject(doc, s, inst, path); err != nil {
			return err
		}
		if err := checkArray(doc, s, inst, path); err != nil {
			return err
		}
		if err := checkString(s, inst, path); err != nil {
			return err
		}
		if err := checkNumber(s, inst, path); err != nil {
			return err
		}
		return nil
	default:
		return fmt.Errorf("%s: invalid schema", path)
	}
}

func (d *schemaDoc) resolve(ref string) (any, error) {
	ref = strings.TrimPrefix(ref, "record.schema.json")
	if !strings.HasPrefix(ref, "#/") && !strings.HasPrefix(ref, "#") {
		return nil, fmt.Errorf("unsupported $ref %q", ref)
	}
	ref = strings.TrimPrefix(ref, "#")
	ref = strings.TrimPrefix(ref, "/")
	if ref == "" {
		return d.raw, nil
	}
	cur := any(d.raw)
	for _, part := range strings.Split(ref, "/") {
		m, ok := cur.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("unresolved $ref %q", ref)
		}
		cur, ok = m[part]
		if !ok {
			return nil, fmt.Errorf("unresolved $ref %q", ref)
		}
	}
	return cur, nil
}

func checkType(s map[string]any, inst any, path string) error {
	t, ok := s["type"]
	if !ok {
		return nil
	}
	match := func(want string) bool {
		switch want {
		case "object":
			_, ok := inst.(map[string]any)
			return ok
		case "array":
			_, ok := inst.([]any)
			return ok
		case "string":
			_, ok := inst.(string)
			return ok
		case "integer":
			switch n := inst.(type) {
			case float64:
				return n == float64(int64(n))
			case json.Number:
				_, err := n.Int64()
				return err == nil
			default:
				return false
			}
		case "number":
			switch inst.(type) {
			case float64, json.Number:
				return true
			default:
				return false
			}
		case "boolean":
			_, ok := inst.(bool)
			return ok
		case "null":
			return inst == nil
		default:
			return false
		}
	}
	switch tt := t.(type) {
	case string:
		if !match(tt) {
			return fmt.Errorf("%s: want type %s", path, tt)
		}
	case []any:
		for _, x := range tt {
			if w, ok := x.(string); ok && match(w) {
				return nil
			}
		}
		return fmt.Errorf("%s: type not in union", path)
	}
	return nil
}

func checkConstEnum(s map[string]any, inst any, path string) error {
	if c, ok := s["const"]; ok {
		if !jsonEqual(c, inst) {
			return fmt.Errorf("%s: want const %v (got %v)", path, c, inst)
		}
	}
	if e, ok := s["enum"].([]any); ok {
		for _, v := range e {
			if jsonEqual(v, inst) {
				return nil
			}
		}
		return fmt.Errorf("%s: value not in enum", path)
	}
	return nil
}

func checkCombinators(doc *schemaDoc, s map[string]any, inst any, path string) error {
	if one, ok := s["oneOf"].([]any); ok {
		var n int
		var last error
		for i, sub := range one {
			if err := applySchema(doc, sub, inst, path); err != nil {
				last = err
				continue
			}
			n++
			_ = i
		}
		if n != 1 {
			if last != nil && n == 0 {
				return fmt.Errorf("%s: no oneOf branch matched: %v", path, last)
			}
			return fmt.Errorf("%s: oneOf matched %d branches", path, n)
		}
	}
	if all, ok := s["allOf"].([]any); ok {
		for _, sub := range all {
			if err := applySchema(doc, sub, inst, path); err != nil {
				return err
			}
		}
	}
	if cond, ok := s["if"]; ok {
		if applySchema(doc, cond, inst, path) == nil {
			if thenS, ok := s["then"]; ok {
				return applySchema(doc, thenS, inst, path)
			}
		} else if elseS, ok := s["else"]; ok {
			return applySchema(doc, elseS, inst, path)
		}
	}
	return nil
}

func checkObject(doc *schemaDoc, s map[string]any, inst any, path string) error {
	obj, ok := inst.(map[string]any)
	if !ok {
		return nil
	}
	if req, ok := s["required"].([]any); ok {
		for _, r := range req {
			key, _ := r.(string)
			if _, has := obj[key]; !has {
				return fmt.Errorf("%s: missing required property %q", path, key)
			}
		}
	}
	props, _ := s["properties"].(map[string]any)
	add, hasAdd := s["additionalProperties"]
	uneval, hasUneval := s["unevaluatedProperties"]
	closed := false
	if hasAdd {
		if b, ok := add.(bool); ok && !b {
			closed = true
		}
	}
	if hasUneval {
		if b, ok := uneval.(bool); ok && !b {
			closed = true
		}
	}
	for k, v := range obj {
		sub, known := props[k]
		if known {
			if err := applySchema(doc, sub, v, path+"."+k); err != nil {
				return err
			}
			continue
		}
		if closed {
			return fmt.Errorf("%s: unknown property %q", path, k)
		}
	}
	return nil
}

func checkArray(doc *schemaDoc, s map[string]any, inst any, path string) error {
	arr, ok := inst.([]any)
	if !ok {
		return nil
	}
	if m, ok := s["minItems"].(float64); ok && len(arr) < int(m) {
		return fmt.Errorf("%s: want at least %d items", path, int(m))
	}
	if items, ok := s["items"]; ok {
		for i, v := range arr {
			if err := applySchema(doc, items, v, fmt.Sprintf("%s[%d]", path, i)); err != nil {
				return err
			}
		}
	}
	if contains, ok := s["contains"]; ok {
		okOne := false
		for _, v := range arr {
			if applySchema(doc, contains, v, path) == nil {
				okOne = true
				break
			}
		}
		if !okOne {
			return fmt.Errorf("%s: array does not contain required item %v", path, contains)
		}
	}
	return nil
}

func checkNumber(s map[string]any, inst any, path string) error {
	var n float64
	switch v := inst.(type) {
	case float64:
		n = v
	case json.Number:
		f, err := v.Float64()
		if err != nil {
			return nil
		}
		n = f
	default:
		return nil
	}
	if m, ok := s["minimum"].(float64); ok && n < m {
		return fmt.Errorf("%s: want >= %v (got %v)", path, m, n)
	}
	if m, ok := s["maximum"].(float64); ok && n > m {
		return fmt.Errorf("%s: want <= %v (got %v)", path, m, n)
	}
	if m, ok := s["exclusiveMinimum"].(float64); ok && n <= m {
		return fmt.Errorf("%s: want > %v (got %v)", path, m, n)
	}
	if m, ok := s["exclusiveMaximum"].(float64); ok && n >= m {
		return fmt.Errorf("%s: want < %v (got %v)", path, m, n)
	}
	return nil
}

func checkString(s map[string]any, inst any, path string) error {
	str, ok := inst.(string)
	if !ok {
		return nil
	}
	if m, ok := s["minLength"].(float64); ok && len([]rune(str)) < int(m) {
		return fmt.Errorf("%s: string shorter than minLength", path)
	}
	return nil
}

func jsonEqual(a, b any) bool {
	ab, _ := json.Marshal(a)
	bb, _ := json.Marshal(b)
	return string(ab) == string(bb)
}
