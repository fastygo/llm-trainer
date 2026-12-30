package trainer

import (
	"time"

	"github.com/fastygo/server/pkg/domain"
)

// Collection names in the Entity v3 model. Langfuse vocabulary plus training screens.
const (
	ColDatasets        = "datasets"
	ColDatasetItems    = "dataset_items"
	ColDatasetVersions = "dataset_versions"
	ColEvalSuites      = "eval_suites"
	ColEvalCases       = "eval_cases"
	ColExperiments     = "experiments"
	ColScores          = "scores"
	ColRuns            = "runs"
	ColModels          = "models"
	ColAdapters        = "adapters"
	ColSweeps          = "sweeps"
	ColReviewBatches   = "review_batches"
	ColExports         = "exports"
	ColBundles         = "bundles"
)

// CapApprove is the owner-only capability for spend approval, reject, and promote.
// RoleAdmin includes schema.write; RoleWrite and DefaultAgentPrincipal do not.
const CapApprove = domain.CapSchemaWrite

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
	RunSFT       = "sft"
	RunDPO       = "dpo"
	RunEmbedding = "embedding"
	RunMerge     = "merge"
)

const (
	SplitTrain       = "train"
	SplitHoldoutEval = "holdout_eval"
	SplitUnseen      = "unseen"
)

// DefaultLeaseTTL is how long a worker may hold a running job before another worker may steal it.
const DefaultLeaseTTL = 5 * time.Minute

// DefaultPromoteThreshold is the mean score required on holdout_eval + unseen before promote.
const DefaultPromoteThreshold = 0.7
