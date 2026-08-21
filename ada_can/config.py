"""
Argument parser and shared constants for ADA-CAN.

The core CAN/CLUE arguments are copied verbatim from the monolith (same names,
defaults, types) so any existing invocation parses identically. New arguments
are added for data/log paths and the extra ADA samplers; their defaults do not
affect the baseline/clue/random code paths.
"""
import argparse

from ada_can.models import get_model_names
from ada_can.samplers import SAMPLER_NAMES
from ada_can.data import DEFAULT_DATA_ROOT

# Display class names (capital 'None'), matching the list the monolith passed to
# the visualiser. (data.CLASS_NAMES keeps lowercase 'none' for class counting.)
CLASS_NAMES = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring',
               'Loc', 'Random', 'Scratch', 'Near-full', 'None']

def build_parser():
    parser = argparse.ArgumentParser(
        description='CAN with initial labeled samples + multi-round ADA selection')

    parser.add_argument('-d', '--data', metavar='DATA')
    parser.add_argument('--num-samples-per-class', default=3, type=int,
                        help='initial labeled samples per class '
                             '(0 = no initial labels, default: 3)')
    parser.add_argument('--train-resizing', default='default', type=str)
    parser.add_argument('--val-resizing',   default='default', type=str)
    parser.add_argument('--auto-augment', default='rand-m10-n2-mstd2',
                        type=str)
    parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet34',
                        choices=get_model_names())
    parser.add_argument('--width',          default=2048, type=int)
    parser.add_argument('--bottleneck-dim', default=512,  type=int)
    parser.add_argument('--no-pool',   action='store_true', default=False)
    parser.add_argument('--pretrained-backbone', default=None, type=str)
    parser.add_argument('--finetune',  action='store_true', default=False)
    parser.add_argument('--trade-off-cls-strong',    default=0.1, type=float)
    parser.add_argument('--eta',       default=1,    type=float)
    parser.add_argument('--threshold', default=0.95, type=float)
    parser.add_argument('-b', '--batch-size', default=32,    type=int)
    parser.add_argument('--lr',  default=0.001, type=float)
    parser.add_argument('--lr-scheduler', default='exp',
                        choices=['exp', 'cos'])
    parser.add_argument('--lr-gamma', default=0.0002, type=float)
    parser.add_argument('--lr-decay', default=0.75,   type=float)
    parser.add_argument('--wd',  default=5e-3,  type=float)
    parser.add_argument('-j', '--workers', default=4,   type=int)
    parser.add_argument('--epochs',         default=100, type=int)
    parser.add_argument('-i', '--iters-per-epoch', default=100, type=int)
    parser.add_argument('-p', '--print-freq',      default=100, type=int)
    parser.add_argument('--seed', default=None, type=int,
                        help='seed for model initialisation + training RNG')
    parser.add_argument('--phase', default='train',
                        choices=['train', 'test'])
    parser.add_argument('--split-seed', type=int, default=None,
                        help='seed for dataset splitting AND active sampling '
                             '(defaults to --seed)')

    # ── paths ────────────────────────────────────────────────────────────────
    parser.add_argument('--data-root', default=DEFAULT_DATA_ROOT, type=str,
                        help='directory holding wm811k-64.npz and '
                             'mixed2m38-64-single.npz (default: <ADACAN-main>/data)')
    parser.add_argument('--log-root', default='dst_clue', type=str,
                        help='root directory for run outputs (default: dst_clue)')
    parser.add_argument('--direction', default='forward',
                        choices=['forward', 'reverse'],
                        help="domain adaptation direction: forward = WM811K -> "
                             "MixedWM38 (default); reverse = MixedWM38 -> WM811K")

    # ── ADA selection (shared) ────────────────────────────────────────────────
    parser.add_argument('--budget', dest='budget',
                        default=27, type=int,
                        help='total active selections across all rounds '
                             '(0 = no selection, default: 27). Alias: --budget')
    parser.add_argument('--num-rounds', '--rounds', dest='num_rounds',
                        default=3, type=int,
                        help='number of active selection rounds '
                             '(0 = no selection, default: 3). Alias: --rounds')
    parser.add_argument('--adapt-epochs', default=20, type=int,
                        help='fine-tune epochs per round (default: 20)')
    parser.add_argument('--warmup-epochs', default=5, type=int,
                        help='Phase 1 warm-up epochs (default: 5)')
    parser.add_argument('--softmax-t', default=1.0, type=float,
                        help='softmax temperature for CLUE entropy '
                             'weighting (default: 1.0)')
    parser.add_argument('--sampling-strategy', '--strategy', dest='sampling_strategy',
                        default='clue', type=str, choices=SAMPLER_NAMES,
                        help='active selection strategy (default: clue). Alias: --strategy')
    parser.add_argument('--ldm', default='auto', choices=['auto', 'on', 'off'],
                        help="cross-cutting label-distribution matching (LAMDA): "
                             "re-weight the SOURCE loader to follow the estimated "
                             "target label distribution. auto = on for lamda, off "
                             "otherwise; on/off force it for any sampler (default: auto)")
    parser.add_argument('--ldm-delta', default=0.8, type=float,
                        help='LDM confidence gap (top1-top2) threshold Δ for '
                             '"confident" pseudo-labels in the target-dist estimate '
                             '(default: 0.8)')

    # ── LAMDA ──────────────────────────────────────────────────────────────────
    parser.add_argument('--lamda-selection', default='herding',
                        choices=['herding', 'entropy'],
                        help="LAMDA prototype selection: 'herding' = MMD kernel "
                             "herding (default); 'entropy' = uncertainty top-b "
                             "(selection ablation)")
    parser.add_argument('--lamda-gamma', default=0.0, type=float,
                        help='LAMDA RBF kernel bandwidth γ; 0 = 1/feature_dim '
                             '(the paper rule, = 1/512 for our bottleneck features)')
    # deprecated / ignored (kept for arg-compat). --lamda-dist-matching is
    # superseded by --lamda-selection (selection) and --ldm (label-dist matching).

    # ── DiaNA ───────────────────────────────────────────────────────────────────
    parser.add_argument('--diana-k-feat', default=32, type=int,
                        help='DiaNA top-k feature dims for topk_feat_pred '
                             '(paper: 32 for ResNet-34) (default: 32)')
    parser.add_argument('--diana-conf-thred', default=0.95, type=float,
                        help='DiaNA confidence threshold τ for the confident/'
                             'uncertain split (paper: 0.95) (default: 0.95)')
    parser.add_argument('--diana-beta', default=0.5, type=float,
                        help='DiaNA semi-supervised GMM labeled/unlabeled weight '
                             'β (default: 0.5)')
    parser.add_argument('--diana-gmm-iters', default=20, type=int,
                        help='DiaNA ssGMM max EM iterations (default: 20)')
    parser.add_argument('--diana-gmm-tol', default=0.1, type=float,
                        help='DiaNA ssGMM EM convergence tolerance (default: 0.1)')
    # deprecated / ignored (DiaNA now uses the faithful 4-category ssGMM)

    # ── PDADA ────────────────────────────────────────────────────────────────────
    # PDV component ablations
    # deprecated / ignored: CBE is the repo's training-side pseudo-fill (dropped in
    # selection-only); prototypes are now soft (no conf threshold).

    # -- PDADA fixes (experimental; gated, defaults preserve faithful behavior) --

    parser.add_argument('--log-readiness', default='off', choices=['off', 'on'],
                        help='(experimental) log per-epoch readiness metrics A (aug agreement) and '
                             'P (prototype drift) during baseline training')
    parser.add_argument('--readiness-eval-size', default=2000, type=int,
                        help='(experimental) fixed target subset size for readiness metrics')
    parser.add_argument('--round-trigger', default='fixed', choices=['fixed', 'abal'],
                        help='fire selection rounds on EMA(Abal)>=thr instead of fixed epochs')
    parser.add_argument('--trigger-thr', default=0.6, type=float)
    parser.add_argument('--trigger-ema-beta', default=0.7, type=float)
    parser.add_argument('--trigger-deadlines', default='25,50',
                        help='comma list of global-epoch deadlines per round')
    parser.add_argument('--save-checkpoints-at', default='',
                        help='comma list of completed-epoch counts at which to save '
                             'a resumable checkpoint (baseline runs; needs --log-readiness on)')
    parser.add_argument('--resume-from', default='',
                        help='checkpoint path; enters single-branch mode (Exp 2)')
    parser.add_argument('--branch-strategy', default='random',
                        help='sampler used for the single acquisition in branch mode')
    parser.add_argument('--post-branch-epochs', default=10, type=int,
                        help='epochs of training after the branch acquisition')
    parser.add_argument('--select-pool-cap', default=0, type=int,
                        help='cap the candidate pool for selection (0 = no cap); the '
                             'same subsample is shared by every strategy')
    parser.add_argument('--purity-per-class', default=150, type=int,
                        help='k-NN purity: samples per class in the stratified subset')
    parser.add_argument('--purity-k', default=20, type=int,
                        help='k-NN purity: neighbourhood size reported in Table 1')
    parser.add_argument('--round-strategies', default='',
                        help='(experimental) comma-separated per-round strategy schedule '
                             '(e.g. random,clue); empty = use --sampling-strategy every round')

    # -- LADA: LAS sampler + PAA training-side augmentation (experimental) --

    return parser
