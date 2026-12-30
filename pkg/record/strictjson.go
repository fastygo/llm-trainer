package record

import (
	"bytes"
	"encoding/json"
	"fmt"
)

// rejectDuplicateKeys walks a JSON value and fails if any object repeats a key.
func rejectDuplicateKeys(raw []byte) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	return walkDup(dec, "$")
}

func walkDup(dec *json.Decoder, path string) error {
	tok, err := dec.Token()
	if err != nil {
		return fmt.Errorf("invalid JSON: %w", err)
	}
	switch t := tok.(type) {
	case json.Delim:
		switch t {
		case '{':
			seen := map[string]bool{}
			for dec.More() {
				k, err := dec.Token()
				if err != nil {
					return fmt.Errorf("invalid JSON: %w", err)
				}
				key, ok := k.(string)
				if !ok {
					return fmt.Errorf("%s: object key must be a string", path)
				}
				if seen[key] {
					return fmt.Errorf("%s: duplicate key %q", path, key)
				}
				seen[key] = true
				if err := walkDup(dec, path+"."+key); err != nil {
					return err
				}
			}
			end, err := dec.Token()
			if err != nil {
				return fmt.Errorf("invalid JSON: %w", err)
			}
			if end != json.Delim('}') {
				return fmt.Errorf("%s: expected end of object", path)
			}
		case '[':
			i := 0
			for dec.More() {
				if err := walkDup(dec, fmt.Sprintf("%s[%d]", path, i)); err != nil {
					return err
				}
				i++
			}
			end, err := dec.Token()
			if err != nil {
				return fmt.Errorf("invalid JSON: %w", err)
			}
			if end != json.Delim(']') {
				return fmt.Errorf("%s: expected end of array", path)
			}
		default:
			return fmt.Errorf("%s: unexpected delimiter %v", path, t)
		}
	}
	return nil
}
