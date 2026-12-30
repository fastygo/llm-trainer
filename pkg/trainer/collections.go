package trainer

import "time"

// Collection names in the Entity v3 model. Langfuse vocabulary plus training screens.
const (
	ColDatasets     = "datasets"
	ColDatasetItems = "dataset_items"
	ColEvalSuites   = "eval_suites"
	ColEvalCases    = "eval_cases"
	ColExperiments  = "experiments"
	ColScores       = "scores"
	ColRuns         = "runs"
	ColModels       = "models"
	ColExports      = "exports"
	ColBundles      = "bundles"
)

// Run statuses. Creating a run always lands in pending_approval.
const (
	StatusPendingApproval = "pending_approval"
	StatusQueued          = "queued"
	StatusRunning         = "running"
	StatusSucceeded       = "succeeded"
	StatusFailed          = "failed"
	StatusRejected        = "rejected"
	StatusCancelled       = "cancelled"
)

const (
	ApprovalPending  = "pending"
	ApprovalApproved = "approved"
	ApprovalRejected = "rejected"
)

const (
	RunSFT = "sft"
	RunDPO = "dpo"
)

const (
	SplitHoldoutEval = "holdout_eval"
	SplitUnseen      = "unseen"
)

// DefaultLeaseTTL is how long a worker may hold a running job before another worker may steal it.
const DefaultLeaseTTL = 5 * time.Minute

// DefaultPromoteThreshold is the mean score required on holdout_eval + unseen before promote.
const DefaultPromoteThreshold = 0.7
