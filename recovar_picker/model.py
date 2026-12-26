"""
The RECOVAR picker's model (in progress): multiscale causal students, one causal trunk with a Gaussian forecast per time
scale, trained on unlabeled continuous data. Two are kept (user, 2026-12-27); neither reads a pick, a label or a RECOVAR
score.

  Trunk:       a causal trunk works at 1 sample per step (3 residual layers, kernel 3, dilation 1, 2, 4, CHANNELS
               channels), then halves the rate again and again with a causal strided conv (kernel 4, stride 2: a step
               sees its own two finer steps and the two before), each time followed by 3 such layers; stage k has
               steps (blocks) of s = 2**k samples. Each stage has its own heads (past pool, 1x1 convs), and stage k's
               step j ends at sample (j+1)*s - 1.
               --arch shared     6 scales, 0.01 ... 0.32 s; reaches back 976 samples, inside its lead
               --arch shared10  10 scales, 0.01 ... 5.12 s; reaches back ~158 s, so the coarse stages see zero padding
                                before the input, at training and at test alike
               --arch shared11  11 scales, 0.01 ... 10.24 s
  Window:      the input is LEADS[arch] samples before the window plus the 60 s window rounded up to a multiple of the
               largest scale; the lead is a multiple of every scale, so every scale's blocks start at the window
               start. A step is trained only if its block lies inside the 60 s window.
  Beliefs:     per scale, head A is a belief about the target Y_i given x up to block i, head B about the next block's
               Y_i+1 given the same. Both are independent Gaussians, sigma = SIG_MIN + softplus(rho). The past-only
               CMI of block i is KL(A(i) || B(i-1)): two beliefs about the same Y_i, with and without block i.
  Heads:       --head spectrum_gauss (CMI detector): Y = the spectrum of the covariance matrix of the next 10 s, 60
               standardized log10 eigenvalues (spectrum_targets); loss beta_nll, CMI diag_kl. To be replaced by the
               Fourier spectrum of the future window (user, 2026-12-27): these 60 numbers mostly measure loudness.
               --head klf_gauss (KL-forecast picker): Y = log(1 + the largest KL-picker statistic of the next 1 s)
               (kl_targets); loss gauss_nll, CMI gauss_kl. The forecast's upward change mu_A(i) - mu_B(i-1) picks best.

Input: inputs.py. Targets: spectrum_targets.py, kl_targets.py. Training: train_test_environment.picker.
"""
import numpy as np

W60 = 6000                                             # samples of a 60 s training window

# The trunks: the scales (samples per step) with a head, and the lead fed before the window (a multiple of the
# largest scale, so every scale's blocks start at the window start).
ARCH_SCALES = {"shared": tuple(2 ** k for k in range(6)),
               "shared10": tuple(2 ** k for k in range(10)),
               "shared11": tuple(2 ** k for k in range(11))}
LEADS = {"shared": 992, "shared10": 512, "shared11": 1024}
ARCHS = tuple(ARCH_SCALES)
assert all(LEADS[a] % max(ARCH_SCALES[a]) == 0 for a in ARCHS)
SHARED_DILATIONS = (1, 2, 4)                           # per stage of the trunk
CHANNELS = 32
SPEC_DIM = 60                                          # spectrum_targets.DIM: 5 dilations x 12 eigenvalues
HEAD_DIMS = {"spectrum_gauss": SPEC_DIM, "klf_gauss": 1}   # head -> numbers forecast
HEADS = tuple(HEAD_DIMS)
BETA = 0.5                                             # beta_nll weight stop_gradient(sigma ** (2 BETA))
SIG_MIN = 0.05                                         # sigma = SIG_MIN + softplus(rho)


def scales_of(arch):
    """The scales (samples per step) the trunk has a head for."""
    return ARCH_SCALES[arch]


def w_in(arch):
    """The 60 s window rounded up to whole blocks of the trunk's largest scale."""
    smax = max(ARCH_SCALES[arch])
    return -(-W60 // smax) * smax


def t_in(arch):
    """Samples fed per window: the lead plus the window rounded up to whole blocks."""
    return LEADS[arch] + w_in(arch)


def past_pool(f, lead):
    """Running mean and running soft maximum (log-mean-exp) of f over every step from index `lead`
    (the window start) up to and including t; zeros before it."""
    import tensorflow as tf
    g = f[:, lead:]
    n = tf.cast(tf.range(1, tf.shape(g)[1] + 1), g.dtype)[None, :, None]
    mean = tf.cumsum(g, axis=1) / n
    soft_max = tf.math.cumulative_logsumexp(g, axis=1) - tf.math.log(n)
    return tf.pad(tf.concat([mean, soft_max], axis=-1), [[0, 0], [lead, 0], [0, 0]])


def build_model(arch, head, start=None):
    """The causal student; outputs [head A of each scale] then [head B of each scale], (batch, steps, 2 * numbers) as
    interleaved (mu, rho). start: the heads' initial (mu, rho) for klf_gauss (klf_stats); spectrum_gauss starts at
    N(0, 1)."""
    import tensorflow as tf
    if arch not in ARCHS or head not in HEADS:
        raise ValueError(f"arch must be one of {ARCHS} and head one of {HEADS}; got {arch}, {head}")
    L = tf.keras.layers
    lead, n = LEADS[arch], HEAD_DIMS[head]
    init = tf.keras.initializers.Constant(list(start) if head == "klf_gauss" and start else diag_start(n))
    inp = tf.keras.Input((None, 3))
    h = L.Conv1D(CHANNELS, 1, name="in")(inp)
    heads_a, heads_b = [], []
    for k, s in enumerate(ARCH_SCALES[arch]):
        if k:
            # Two zeros in front and a valid kernel of 4, stride 2: step j reads finer steps 2j-2 ... 2j+1, so it
            # ends where its block ends (Keras' causal padding would add 3 and end one finer step early).
            h = L.Lambda(lambda z: tf.pad(z, [[0, 0], [2, 0], [0, 0]]), name=f"s{s}_down_pad")(h)
            h = L.Conv1D(CHANNELS, 4, strides=2, name=f"s{s}_down")(h)
        for dil in SHARED_DILATIONS:
            r = L.Conv1D(CHANNELS, 3, dilation_rate=dil, padding="causal", activation="relu", name=f"s{s}_d{dil}")(h)
            r = L.Conv1D(CHANNELS, 1, name=f"s{s}_d{dil}_mix")(r)
            h = L.Add(name=f"s{s}_d{dil}_add")([h, r])
        g = L.ReLU(name=f"s{s}_relu")(h)
        f = L.Conv1D(CHANNELS, 1, name=f"s{s}_pool_in")(g)
        pooled = L.Lambda(past_pool, arguments={"lead": lead // s}, name=f"s{s}_past_pool")(f)
        g = L.Concatenate(name=f"s{s}_concat")([g, pooled])
        g = L.Conv1D(CHANNELS, 1, activation="relu", name=f"s{s}_head")(g)
        heads_a.append(L.Conv1D(2 * n, 1, kernel_initializer="zeros", bias_initializer=init, name=f"s{s}")(g))
        heads_b.append(L.Conv1D(2 * n, 1, kernel_initializer="zeros", bias_initializer=init, name=f"s{s}_next")(g))
    return tf.keras.Model(inp, heads_a + heads_b)


def block_ends(s, length):
    """Input index at which each coarse step of scale s becomes available: the last sample of its block."""
    return np.arange(length // s) * s + s - 1


def train_weights(s, arch, ahead=0):
    """1 for coarse steps whose block lies inside the 60 s window, else 0. ahead = a: the block a steps later must
    lie inside it too (head B: 1)."""
    lead, T = LEADS[arch], t_in(arch)
    k = np.arange(T // s)
    return ((k * s >= lead) & (block_ends(s, T) + ahead * s < lead + W60)).astype(np.float32)


def to_samples(out, s, length):
    """Coarse outputs (..., T/s) of scale s -> per sample (..., length): step k is stamped at the end of its
    block (sample k*s+s-1) and held until the next block ends; NaN before the first block ends."""
    t = np.arange(length)
    k = (t + 1) // s - 1
    res = np.full(out.shape[:-1] + (length,), np.nan, np.float32)
    ok = (k >= 0) & (k < out.shape[-1])
    res[..., ok] = out[..., k[ok]]
    return res


def gauss_nll(y, out):
    """klf_gauss: -log p(y | x) in nats per step. out (..., 2n) = (mu, rho) pairs, sigma = SIG_MIN + softplus(rho);
    y (..., n)."""
    import tensorflow as tf
    mu, sig = out[..., 0::2], SIG_MIN + tf.nn.softplus(out[..., 1::2])
    return tf.reduce_mean(0.5 * tf.square((y - mu) / sig) + tf.math.log(sig), axis=-1) + 0.5 * np.log(2 * np.pi)


def beta_nll(y, out):
    """spectrum_gauss: the Gaussian negative log-likelihood of each number, weighted by
    stop_gradient(sigma ** (2 BETA)) (beta-NLL), summed over the numbers. out (..., 2n) = (mu, rho) pairs,
    sigma = SIG_MIN + softplus(rho); y (..., n), any float dtype. The weight carries no gradient: it only
    rescales each number's NLL, so confident (predictable) numbers no longer get the 1 / sigma ** 2 boost of the mean's gradient."""
    import tensorflow as tf
    mu, sig = out[..., 0::2], SIG_MIN + tf.nn.softplus(out[..., 1::2])
    z = (tf.cast(y, out.dtype) - mu) / sig
    nll = 0.5 * tf.square(z) + tf.math.log(sig) + 0.5 * np.log(2 * np.pi)
    return tf.reduce_sum(tf.stop_gradient(sig ** (2 * BETA)) * nll, axis=-1)


def diag_start(D=SPEC_DIM):
    """spectrum_gauss head start bias: (mu, rho) = (0, rho with sigma 1) per number, i.e. N(0, 1) (standardized)."""
    return [0.0, float(np.log(np.expm1(1.0 - SIG_MIN)))] * D


def diag_kl(out_a, out_b):
    """KL(A || B) in nats between two spectrum_gauss outputs (numpy, (..., 2n)): the sum of the n one-dimensional KLs."""
    return gauss_kl(out_a[..., 0::2], out_a[..., 1::2], out_b[..., 0::2], out_b[..., 1::2]).sum(-1)


def gauss_kl(mu_a, rho_a, mu_b, rho_b):
    """KL(N_a || N_b) in nats from two heads' (mu, rho) (numpy). For klf_gauss, KL(A(i) || B(i-1)) is the past-only
    pointwise CMI of block i with the KL forecast Y_i."""
    sa = SIG_MIN + np.logaddexp(0.0, rho_a)
    sb = SIG_MIN + np.logaddexp(0.0, rho_b)
    return np.log(sb / sa) + (sa ** 2 + (mu_a - mu_b) ** 2) / (2 * sb ** 2) - 0.5
