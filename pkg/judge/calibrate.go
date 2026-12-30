package judge

import "math"

// CalibrationPair is one human label versus a model-judge score on the same case.
type CalibrationPair struct {
	Axis  string
	Human float64
	Model float64
}

// CalibrationReport is MAE and bias of a model judge against human labels.
type CalibrationReport struct {
	N      int                `json:"n"`
	MAE    float64            `json:"mae"`
	Bias   float64            `json:"bias"`
	ByAxis map[string]float64 `json:"byAxis"`
	Usable bool               `json:"usable"`
	Note   string             `json:"note"`
}

// Calibrate compares GigaChat (or any model judge) scores to human labels.
func Calibrate(pairs []CalibrationPair) CalibrationReport {
	rep := CalibrationReport{ByAxis: map[string]float64{}, Note: "Planning figure, not a certificate of agreement."}
	if len(pairs) == 0 {
		rep.Note = "No overlapping human and model scores."
		return rep
	}
	var abs, signed float64
	axisAbs := map[string]float64{}
	axisN := map[string]int{}
	for _, p := range pairs {
		d := p.Model - p.Human
		abs += math.Abs(d)
		signed += d
		axisAbs[p.Axis] += math.Abs(d)
		axisN[p.Axis]++
	}
	n := float64(len(pairs))
	rep.N = len(pairs)
	rep.MAE = round4(abs / n)
	rep.Bias = round4(signed / n)
	for axis, s := range axisAbs {
		rep.ByAxis[axis] = round4(s / float64(axisN[axis]))
	}
	rep.Usable = rep.MAE <= 0.25 && rep.N >= 5
	return rep
}

func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}
