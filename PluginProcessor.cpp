// =====================================================================
//  Impro-Tune DSP engine v2 (no JUCE dependency -> unit-testable)
//   * YIN pitch tracker: adaptive window, adaptive noise floor,
//     octave-jump protection, confidence output
//   * Two correction styles: RAI/STAIFI (instant) and EASTERN
//     (keeps vibrato / slides, corrects the note centre only)
//   * Pitch-synchronous shifter (period-aligned jumps + cross-fade)
//   * LPC lattice formant preservation (shift the residual, keep envelope)
// =====================================================================
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace impro
{
struct ScaleDef { const char* name; int n; double cents[9]; double shift; };

static const ScaleDef kScales[17] = {
    {"Rast",       7, {0,200,350,500,700,900,1050},            0},
    {"Bayati",     7, {0,150,300,500,700,800,1000},            0},
    {"Hijaz",      7, {0,100,400,500,700,800,1000},            0},
    {"Hijazkar",   7, {0,100,400,500,700,800,1100},            0},
    {"Kurd",       7, {0,100,300,500,700,800,1000},            0},
    {"Nahawand",   8, {0,200,300,500,700,800,1000,1100},      0},
    {"Ajam",       7, {0,200,400,500,700,900,1100},            0},
    {"Sikah",      7, {0,150,350,550,700,850,1050},          -50},
    {"Saba",       7, {0,150,300,400,700,800,1000},            0},
    {"Huzam",      7, {0,150,350,450,750,850,1050},          -50},
    {"Nikriz",     7, {0,200,300,600,700,900,1000},            0},
    {"Nawa Athar", 7, {0,200,300,600,700,800,1100},            0},
    {"Suznak",     7, {0,200,350,500,700,800,1100},            0},
    {"Jiharkah",   7, {0,200,400,500,700,900,1050},            0},
    {"Farahfaza",  8, {0,200,300,500,700,800,1000,1100},      0},
    {"Pentatonic Minor", 5, {0,300,500,700,1000},               0},
    {"Pentatonic Major", 5, {0,200,400,700,900},                0}
};

inline double nearestNote(double midi, int mode, int tonicPc)
{
    const ScaleDef& s = kScales[std::max(0, std::min(16, mode))];
    const double base = tonicPc + s.shift / 100.0;
    const double oct = std::floor((midi - base) / 12.0);
    double best = midi, err = 1e9;
    for (int o = -1; o <= 1; ++o)
        for (int i = 0; i < s.n; ++i)
        {
            const double c = base + (oct + o) * 12.0 + s.cents[i] / 100.0;
            const double e = std::fabs(c - midi);
            if (e < err) { err = e; best = c; }
        }
    return best;
}

// ---------------------------------------------------------------------
class PitchTracker
{
public:
    void prepare(double sampleRate)
    {
        fs = sampleRate;
        D = std::max(1, (int) std::lround(fs / 11025.0));
        fsd = fs / D;
        tauCap = (int) (fsd / 70.0) + 2;
        setRange(70.0, 1100.0);
        hop = std::max(32, (int) (0.0043 * fs));
        ring.assign(R, 0.0f);
        lin.assign((size_t) (Wmax + tauCap + 4), 0.0f);
        dif.assign((size_t) tauCap + 3, 0.0f);
        cm = dif;
        reset();
    }
    void setRange(double fminHz, double fmaxHz)   // detection range (register / layer)
    {
        tauMax = std::min(tauCap, (int) (fsd / std::max(40.0, fminHz)) + 2);
        tauMin = std::max(2, (int) (fsd / std::min(1500.0, fmaxHz)));
    }
    void reset()
    {
        std::fill(ring.begin(), ring.end(), 0.0f);
        rpos = 0; acc = 0.0; accN = 0; hopCnt = 0;
        isVoiced = false; f0 = 0.0; period = 0.0; conf = 0.0; floorRms = 0.0;
        havePrev = false; prevTau = 0.0; missed = 0; pending = 0.0;
    }
    bool push(float x)
    {
        acc += x;
        if (++accN >= D) { ring[(size_t) ((unsigned) rpos & (R - 1))] = (float) (acc / D); ++rpos; acc = 0.0; accN = 0; }
        if (++hopCnt >= hop) { hopCnt = 0; analyse(); return true; }
        return false;
    }
    bool voiced() const { return isVoiced; }
    double hz() const { return f0; }
    double periodSamples() const { return period; }
    double confidence() const { return conf; }
    double noiseFloor() const { return floorRms; }
private:
    int localMin(int centre, double frac) const
    {
        int a = std::max(tauMin, (int) std::floor(centre * (1.0 - frac))), b = std::min(tauMax - 1, (int) std::ceil(centre * (1.0 + frac)));
        int mi = a; for (int t = a; t <= b; ++t) if (cm[(size_t) t] < cm[(size_t) mi]) mi = t; return mi;
    }
    void analyse()
    {
        const int total = Wmax + tauMax;
        for (int i = 0; i < total; ++i)
            lin[(size_t) i] = ring[(size_t) ((unsigned) (rpos - total + i) & (R - 1))];
        double e = 0.0;
        for (int i = total - Wmax; i < total; ++i) e += (double) lin[(size_t) i] * lin[(size_t) i];
        const double rms = std::sqrt(e / Wmax);
        if (rms < 1.0e-4) { markUnvoiced(); floorRms = std::min(floorRms > 0 ? floorRms : rms, rms); return; }   // below -80 dBFS

        const int W = havePrev ? std::max(96, std::min(Wmax, (int) (2.0 * prevTau) + 8)) : Wmax;
        for (int tau = 1; tau <= tauMax; ++tau)
        {
            const float* a = lin.data() + (total - W); const float* b = a - tau; float s = 0.0f;
            for (int j = 0; j < W; ++j) { const float d = a[j] - b[j]; s += d * d; }
            dif[(size_t) tau] = s;
        }
        cm[0] = 1.0f; double run = 0.0;
        for (int tau = 1; tau <= tauMax; ++tau)
        {
            run += dif[(size_t) tau];
            cm[(size_t) tau] = run > 1e-14 ? (float) (dif[(size_t) tau] * tau / run) : 1.0f;
        }
        int best = -1; float lowest = 2.0f; int lowAt = tauMin;
        for (int tau = tauMin; tau < tauMax; ++tau) if (cm[(size_t) tau] < lowest) { lowest = cm[(size_t) tau]; lowAt = tau; }
        for (int tau = tauMin; tau < tauMax; ++tau)
            if (cm[(size_t) tau] < 0.18f)
            {
                while (tau + 1 < tauMax && cm[(size_t) tau + 1] < cm[(size_t) tau]) ++tau;
                best = tau; break;
            }
        if (best < 0 && lowest < 0.30f) best = lowAt;

        // noise floor: learn only from clearly aperiodic frames (never from singing)
        if (lowest > 0.55f) floorRms = floorRms <= 0.0 ? rms : floorRms + (rms < floorRms ? 0.3 : 0.02) * (rms - floorRms);

        if (best < 0 || rms < 2.0 * floorRms) { markUnvoiced(); return; }

        // octave-jump protection: a one-hop octave jump must be confirmed by the next hop
        if (havePrev)
        {
            const double q = best / prevTau;
            if (std::fabs(q - 2.0) < 0.25 || std::fabs(q - 0.5) < 0.12)
            {
                if (pending > 0.0 && std::fabs(best - pending) <= 2.0) pending = 0.0;
                else
                {
                    pending = best;
                    const int alt = localMin((int) std::lround(prevTau), 0.06);
                    if (cm[(size_t) alt] < 0.35f) best = alt;
                }
            }
            else pending = 0.0;
        }
        double ti = best;
        if (best > 1 && best < tauMax - 1)
        {
            const double a = cm[(size_t) best - 1], b = cm[(size_t) best], c = cm[(size_t) best + 1];
            const double den = a - 2.0 * b + c;
            if (std::fabs(den) > 1e-12) ti += std::max(-1.0, std::min(1.0, 0.5 * (a - c) / den));
        }
        f0 = fsd / ti; period = ti * D; conf = 1.0 - cm[(size_t) best]; isVoiced = true;
        havePrev = true; prevTau = ti; missed = 0;
    }
    void markUnvoiced() { isVoiced = false; conf = 0.0; if (++missed > 5) { havePrev = false; pending = 0.0; } }

    static constexpr int R = 1024, Wmax = 256;
    double fs = 44100.0, fsd = 11025.0, acc = 0.0, f0 = 0.0, period = 0.0, conf = 0.0, floorRms = 0.0, prevTau = 0.0, pending = 0.0;
    int D = 4, tauMax = 160, tauMin = 10, tauCap = 160, hop = 200, rpos = 0, accN = 0, hopCnt = 0, missed = 0;
    bool isVoiced = false, havePrev = false;
    std::vector<float> ring, lin, dif, cm;
};

// ---------------------------------------------------------------------
//  LPC spectral envelope (reflection coefficients) for formant preservation
// ---------------------------------------------------------------------
class FormantLPC
{
public:
    static constexpr int MAXP = 24;
    void prepare(double fs)
    {
        order = fs > 60000.0 ? 20 : 16;
        N = std::max(256, std::min(1536, (int) (0.016 * fs)));
        ring.assign(2048, 0.0f); win.assign((size_t) N, 0.0); lagw.assign((size_t) order + 1, 1.0);
        for (int i = 0; i < N; ++i) win[(size_t) i] = 0.5 - 0.5 * std::cos(6.283185307179586 * (i + 0.5) / N);
        for (int l = 0; l <= order; ++l) { const double w = 6.283185307179586 * 60.0 * l / fs; lagw[(size_t) l] = std::exp(-0.5 * w * w); }
        pos = 0; std::fill(kT, kT + MAXP, 0.0);
    }
    void push(float x) { ring[(size_t) ((unsigned) pos & 2047u)] = x; ++pos; }
    void analyse()
    {
        std::array<double, 1536> x {};
        for (int i = 0; i < N; ++i) x[(size_t) i] = ring[(size_t) ((unsigned) (pos - N + i) & 2047u)] * win[(size_t) i];
        double r[MAXP + 1];
        for (int l = 0; l <= order; ++l) { double s = 0.0; for (int i = 0; i + l < N; ++i) s += x[(size_t) i] * x[(size_t) (i + l)]; r[l] = s * lagw[(size_t) l]; }
        if (r[0] < 1e-9) { for (int i = 0; i < order; ++i) kT[i] = 0.0; return; }
        r[0] *= 1.0 + 5e-5;
        double a[MAXP + 1] = {1.0}, t[MAXP + 1], E = r[0];
        for (int m = 1; m <= order; ++m)
        {
            double acc = r[m]; for (int i = 1; i < m; ++i) acc += a[i] * r[m - i];
            double k = -acc / E; k = std::max(-0.995, std::min(0.995, k));
            for (int i = 1; i < m; ++i) t[i] = a[i] + k * a[m - i];
            for (int i = 1; i < m; ++i) a[i] = t[i];
            a[m] = k; E *= (1.0 - k * k); kT[m - 1] = k;
        }
    }
    int order = 16;
    double kT[MAXP] {};
private:
    int N = 768, pos = 0;
    std::vector<float> ring; std::vector<double> win, lagw;
};

struct Lattice
{
    double st[FormantLPC::MAXP + 1] {};
    void clear() { for (double& v : st) v = 0.0; }
    inline float analysis(float xin, const float* k, int P)
    {
        double fprev = xin, bcur = xin;
        for (int m = 1; m <= P; ++m)
        {
            const double bold = st[m - 1]; st[m - 1] = bcur;
            const double fn = fprev + k[m - 1] * bold, bn = bold + k[m - 1] * fprev;
            fprev = fn; bcur = bn;
        }
        return (float) fprev;
    }
    inline float synthesis(float e, const float* k, int P)
    {
        double bnew[FormantLPC::MAXP + 1]; double f = e;
        for (int m = P; m >= 1; --m)
        {
            const double bold = st[m - 1];
            f = f - k[m - 1] * bold;
            bnew[m] = bold + k[m - 1] * f;
        }
        bnew[0] = f;
        for (int m = 1; m <= P; ++m) st[m - 1] = bnew[m - 1];
        return (float) f;
    }
};

// ---------------------------------------------------------------------
class Engine
{
public:
    void prepare(double sampleRate, int channels)
    {
        fs = sampleRate; nch = std::max(1, std::min(2, channels));
        for (auto& b : buf) b.assign(B, 0.0f);
        trk.prepare(fs); lpc.prepare(fs);
        kRing.assign((size_t) B * FormantLPC::MAXP, 0.0f);
        reset();
        setParams(mode, tonic, eastern, true);
    }
    void reset()
    {
        for (auto& b : buf) std::fill(b.begin(), b.end(), 0.0f);
        std::fill(kRing.begin(), kRing.end(), 0.0f);
        for (auto& l : latA) l.clear();
        for (auto& l : latS) l.clear();
        for (int i = 0; i < FormantLPC::MAXP; ++i) kCur[i] = 0.0f;
        w = 0; ratio = 1.0; ratioTarget = 1.0; Pest = fs * 0.008;
        dA = dB = std::round(lo() + 0.5 * Pest); xfading = false; xf = 1.0;
        unvoiced = 0; haveHeld = false; histN = 0; hIdx = 0; haveCenter = false; slopeSm = 0.0;
        trk.reset();
    }
    void setParams(int m, int t, bool eastern_, bool force = false)
    {
        if (!force && m == mode && t == tonic && eastern_ == eastern) return;
        if (m != mode || t != tonic) haveHeld = false;
        mode = m; tonic = t; eastern = eastern_;
        alpha = 1.0 - std::exp(-1.0 / ((eastern ? eastMs * 0.001 : 0.002) * fs));
        xfInc = 1.0 / (0.003 * fs);
        kSmooth = (float) (1.0 - std::exp(-1.0 / (0.0015 * fs)));
    }
    void setEasternRetuneMs(double ms)
    {
        ms = std::max(1.0, std::min(400.0, ms)); if (std::fabs(ms - eastMs) < 1e-9) return;
        eastMs = ms; if (eastern) alpha = 1.0 - std::exp(-1.0 / (eastMs * 0.001 * fs));
    }
    void setRegister(int r)   // 0 auto, 1 low, 2 mid, 3 high
    {
        if (r == regSel) return; regSel = r;
        static const double lo[4] = {70.0, 70.0, 100.0, 200.0}, hi[4] = {1100.0, 320.0, 560.0, 1100.0};
        trk.setRange(lo[std::max(0, std::min(3, r))], hi[std::max(0, std::min(3, r))]);
    }
    void setFormantPreserve(bool on) { if (on && !formant) { for (auto& l : latA) l.clear(); for (auto& l : latS) l.clear(); } formant = on; }
    void forceRatio(double r) { forced = r; }                 // test hook (<=0 disables)

    void process(float* const* ch, int channels, int n)
    {
        const int nc = std::min(channels, nch);
        const int P = lpc.order;
        for (int i = 0; i < n; ++i)
        {
            float mono = 0.0f;
            for (int c = 0; c < nc; ++c) mono += ch[c][i];
            mono /= (float) nc;
            if (formant) lpc.push(mono);
            if (trk.push(mono)) { if (formant) lpc.analyse(); onEstimate(); }

            if (formant)
            {   // time-varying envelope (smoothed), remembered per sample for the synthesis stage
                float* kw = &kRing[(size_t) w * FormantLPC::MAXP];
                for (int m = 0; m < P; ++m) { kCur[m] += kSmooth * ((float) lpc.kT[m] - kCur[m]); kw[m] = kCur[m]; }
                for (int c = 0; c < nc; ++c) buf[(size_t) c][(size_t) w] = latA[c].analysis(ch[c][i], kw, P);
            }
            else
                for (int c = 0; c < nc; ++c) buf[(size_t) c][(size_t) w] = ch[c][i];

            ratio += alpha * (ratioTarget - ratio);
            if (std::fabs(ratio - 1.0) > 1e-5)
            {
                const double step = 1.0 - ratio;
                dA += step; if (xfading) dB += step;
                if (!xfading)
                {
                    const double Pd = std::max(fs / 1100.0, std::min(fs / 70.0, Pest));
                    const double L = lo(), H = L + Pd + 0.0005 * fs;
                    if (dA < L)      jump(dA + std::ceil((L - dA) / Pd) * Pd);
                    else if (dA > H) jump(dA - std::ceil((dA - H) / Pd) * Pd);
                }
            }
            if (xfading) { xf += xfInc; if (xf >= 1.0) { xf = 1.0; xfading = false; } }

            const int kIdx = (int) (((unsigned) (w - (int) std::lround(dA))) & (unsigned) M);
            const float* ks = &kRing[(size_t) kIdx * FormantLPC::MAXP];
            for (int c = 0; c < nc; ++c)
            {
                const float a = read(buf[(size_t) c].data(), dA);
                const float e = xfading ? (read(buf[(size_t) c].data(), dB) * (1.0f - (float) xf) + a * (float) xf) : a;
                ch[c][i] = formant ? latS[c].synthesis(e, ks, P) : e;
            }
            w = (w + 1) & M;
        }
    }
    double currentRatio() const { return ratio; }
    double lastHz() const { return trk.voiced() ? trk.hz() : 0.0; }
    double currentDelay() const { return dA; }
    double confidence() const { return trk.confidence(); }
    double noiseFloor() const { return trk.noiseFloor(); }
private:
    double lo() const { return 0.001 * fs; }
    void jump(double nd) { dB = dA; dA = nd; xf = 0.0; xfading = true; }
    float read(const float* b, double d) const
    {
        const double pos = (double) w - d;
        const double fl = std::floor(pos);
        const int i1 = (int) fl; const float f = (float) (pos - fl);
        const float y0 = b[(unsigned) (i1 - 1) & M], y1 = b[(unsigned) i1 & M],
                    y2 = b[(unsigned) (i1 + 1) & M], y3 = b[(unsigned) (i1 + 2) & M];
        const float c1 = 0.5f * (y2 - y0), c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3,
                    c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
        return ((c3 * f + c2) * f + c1) * f + y1;
    }
    void onEstimate()
    {
        struct Guard { Engine& e; ~Guard() { if (e.forced > 0.0) e.ratioTarget = e.forced; } } guard { *this };
        if (!trk.voiced())
        {
            if (++unvoiced >= 3) ratioTarget = 1.0;
            if (unvoiced >= 40) { haveHeld = false; histN = 0; haveCenter = false; }
            haveMed = false;
            return;
        }
        unvoiced = 0;
        const double dt = (double) std::max(32, (int) (0.0043 * fs)) / fs;
        const double m = 69.0 + 12.0 * std::log2(trk.hz() / 440.0);
        hist[(size_t) hIdx] = m; hIdx = (hIdx + 1) % 3; histN = std::min(3, histN + 1);
        double med = m;
        if (histN == 3) { std::array<double,3> s = hist; std::sort(s.begin(), s.end()); med = s[1]; }
        Pest = trk.periodSamples();

        double semis;
        if (!eastern)
        {   // RAI / STAIFI: lock each instant to the nearest note, 20-cent hysteresis.
            // The tracker reports the pitch ~8 ms late, so look slightly ahead along the measured slope.
            const double slope = haveMed ? (med - prevMed) / dt : 0.0;
            prevMed = med; haveMed = true;
            const double lead = std::max(-0.25, std::min(0.25, slope * LEAD));
            const double ahead = med + lead;
            double cand = nearestNote(ahead, mode, tonic);
            if (haveHeld && std::fabs(cand - held) > 1e-6)
            {
                const double dHeld = std::fabs(ahead - held), dCand = std::fabs(ahead - cand);
                if (dCand + 0.20 > dHeld && dHeld < 1.5) cand = held;
            }
            held = cand; haveHeld = true;
            semis = held - ahead;
        }
        else
        {   // EASTERN: correct the slowly-moving note centre, keep vibrato and slides
            if (!haveCenter) { center = med; haveCenter = true; slopeSm = 0.0; }
            const double err = med - center;
            const double tc = std::fabs(err) > 0.6 ? 0.015 : 0.12;
            const double before = center;
            center += (1.0 - std::exp(-dt / tc)) * err;
            slopeSm = 0.8 * slopeSm + 0.2 * ((center - before) / dt);
            double cand = nearestNote(center, mode, tonic);
            if (haveHeld && std::fabs(cand - held) > 1e-6)
            {
                const double dHeld = std::fabs(center - held), dCand = std::fabs(center - cand);
                if (dCand + 0.30 > dHeld && dHeld < 1.5) cand = held;
            }
            held = cand; haveHeld = true;
            const double strength = std::max(0.0, std::min(1.0, 1.0 - (std::fabs(slopeSm) - 1.0) / 2.0));
            semis = (held - center) * strength;
        }
        semis = std::max(-1.6, std::min(1.6, semis));
        ratioTarget = std::pow(2.0, semis / 12.0);
    }
    static constexpr int B = 1 << 14, M = B - 1;
    double fs = 44100.0, ratio = 1.0, ratioTarget = 1.0, alpha = 0.01, xfInc = 0.01, Pest = 350.0;
    double dA = 100.0, dB = 100.0, xf = 1.0, held = 0.0, forced = 0.0, center = 0.0, slopeSm = 0.0;
    float kSmooth = 0.02f; double eastMs = 20.0; int regSel = 0; double prevMed = 0.0; bool haveMed = false;
    static constexpr double LEAD = 0.008;
    int nch = 2, w = 0, mode = 0, tonic = 0, unvoiced = 0, histN = 0, hIdx = 0;
    bool eastern = false, xfading = false, haveHeld = false, haveCenter = false, formant = false;
    std::array<double,3> hist {{0.0,0.0,0.0}};
    std::array<std::vector<float>,2> buf;
    std::vector<float> kRing;
    float kCur[FormantLPC::MAXP] {};
    std::array<Lattice,2> latA, latS;
    PitchTracker trk; FormantLPC lpc;
};
} // namespace impro
// =====================================================================
//  Impro-Tune effect modules + processing chain (JUCE-free, unit-tested)
//  Chain: PreComp -> Tune -> Comp -> DeEss -> EQ -> Clipper
//         -> Delay (+Repeat) -> Reverb -> Limiter
// =====================================================================
#include <array>
#include <cstring>
namespace impro
{
inline float dbToLin(float db) { return std::pow(10.0f, db * 0.05f); }
inline float linToDb(float l)  { return 20.0f * std::log10(std::max(l, 1.0e-9f)); }
static const double kPi = 3.14159265358979323846;

struct Params
{
    // tune
    int maqam = 0, tonic = 0, layer = 0; bool oriental = false, tuneOn = true; float retuneMs = 20.0f;
    // pre-tune compressor (light)
    bool preOn = true; float preThresh = -24.0f, preRatio = 1.8f, preAtt = 20.0f, preRel = 200.0f, preMakeup = 0.0f;
    // vocal processor
    bool compOn = true; float compThresh = -18.0f, compRatio = 3.0f, compAtt = 8.0f, compRel = 100.0f, compMakeup = 3.0f;
    bool dsOn = true;   float dsFreq = 6500.0f, dsThresh = -28.0f, dsAmount = 50.0f;
    bool eqOn = true;   float eqLowCut = 80.0f, eqLowG = 0.0f, eqM1F = 350.0f, eqM1G = -1.5f, eqM2F = 3000.0f, eqM2G = 1.5f, eqHiG = 2.0f;
    bool clipOn = true; float clipDrive = 3.0f, clipCeil = -1.0f;
    bool limOn = true;  float limCeil = -1.0f, limRel = 80.0f;
    // delay (Fruity Delay 2 style)
    bool dlyOn = true;  float dlyPan = 0.0f, dlyVol = 70.0f; int dlyMode = 2; float dlyFb = 35.0f, dlyCut = 5000.0f, dlyTime = 300.0f, dlyOff = 0.0f, dlyDry = 100.0f;
    // last-N-seconds repeat
    float repLen = 1.0f, repSpeed = 1.0f; int repCount = 3; float repWet = 80.0f; bool repTrig = false, repStop = false;
    // reverb
    bool rvOn = true; int rvMode = 0; float rvLowCut = 75.0f, rvHighCut = 4000.0f, rvPre = 22.0f, rvSize = 40.0f, rvDiff = 100.0f;
    int rvColor = 0; float rvDecay = 5.0f, rvDamp = 4000.0f, rvDry = 100.0f, rvWet = 20.0f;
};

struct Biquad
{
    double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1[2] = {0, 0}, z2[2] = {0, 0};
    void reset() { z1[0] = z1[1] = z2[0] = z2[1] = 0.0; }
    inline float process(int c, float x)
    {
        const double y = b0 * x + z1[c]; z1[c] = b1 * x - a1 * y + z2[c]; z2[c] = b2 * x - a2 * y; return (float) y;
    }
    void set(double B0, double B1, double B2, double A0, double A1, double A2) { b0 = B0 / A0; b1 = B1 / A0; b2 = B2 / A0; a1 = A1 / A0; a2 = A2 / A0; }
    void lowpass(double fs, double f, double q)  { const double w = 2 * kPi * f / fs, c = std::cos(w), al = std::sin(w) / (2 * q); set((1 - c) / 2, 1 - c, (1 - c) / 2, 1 + al, -2 * c, 1 - al); }
    void highpass(double fs, double f, double q) { const double w = 2 * kPi * f / fs, c = std::cos(w), al = std::sin(w) / (2 * q); set((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + al, -2 * c, 1 - al); }
    void bandpass(double fs, double f, double q) { const double w = 2 * kPi * f / fs, c = std::cos(w), al = std::sin(w) / (2 * q); set(al, 0, -al, 1 + al, -2 * c, 1 - al); }
    void peaking(double fs, double f, double q, double db)
    {
        const double A = std::pow(10.0, db / 40), w = 2 * kPi * f / fs, c = std::cos(w), al = std::sin(w) / (2 * q);
        set(1 + al * A, -2 * c, 1 - al * A, 1 + al / A, -2 * c, 1 - al / A);
    }
    void lowShelf(double fs, double f, double db)
    {
        const double A = std::pow(10.0, db / 40), w = 2 * kPi * f / fs, c = std::cos(w), s = std::sin(w) / std::sqrt(2.0) , t = 2 * std::sqrt(A) * s;
        set(A * ((A + 1) - (A - 1) * c + t), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - t),
            (A + 1) + (A - 1) * c + t, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - t);
    }
    void highShelf(double fs, double f, double db)
    {
        const double A = std::pow(10.0, db / 40), w = 2 * kPi * f / fs, c = std::cos(w), s = std::sin(w) / std::sqrt(2.0), t = 2 * std::sqrt(A) * s;
        set(A * ((A + 1) + (A - 1) * c + t), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - t),
            (A + 1) - (A - 1) * c + t, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - t);
    }
};

// smooth on/off with a 10 ms cross-fade
struct Fade
{
    float m = 0.0f, target = 0.0f, inc = 0.001f; bool init = false;
    void prepare(double fs) { inc = (float) (1.0 / (0.010 * fs)); }
    void set(bool on) { if (!init) { m = on ? 1.0f : 0.0f; init = true; } target = on ? 1.0f : 0.0f; }
    bool settledOff() const { return m <= 0.0f && target <= 0.0f; }
    bool settledOn() const { return m >= 1.0f && target >= 1.0f; }
    inline float next() { if (m < target) m = std::min(target, m + inc); else if (m > target) m = std::max(target, m - inc); return m; }
};

// ---------------------------------------------------------------- compressor
class Compressor
{
public:
    void prepare(double sr) { fs = sr; env = 0.0f; pk = 0.0f; pd = std::exp(-1.0f / (0.008f * (float) fs)); }
    void set(float thr, float ratio, float attMs, float relMs, float makeupDb)
    {
        thresh = thr; ratio_ = std::max(1.0f, ratio); makeup = makeupDb;
        ca = std::exp(-1.0f / (std::max(0.1f, attMs) * 0.001f * (float) fs)); cr = std::exp(-1.0f / (std::max(1.0f, relMs) * 0.001f * (float) fs));
    }
    void process(float* l, float* r, int n)
    {
        const float W = 6.0f;
        for (int i = 0; i < n; ++i)
        {
            const float lvl = std::max(std::fabs(l[i]), std::fabs(r[i]));
            pk = lvl > pk ? lvl : pk * pd;                                  // fast peak detector (~8 ms decay)
            const float db = linToDb(pk), over = db - thresh;
            float gr;
            if (2.0f * over < -W) gr = 0.0f;
            else if (2.0f * std::fabs(over) <= W) { const float t = over + W * 0.5f; gr = (1.0f - 1.0f / ratio_) * t * t / (2.0f * W); }
            else gr = over * (1.0f - 1.0f / ratio_);
            env = gr > env ? ca * env + (1.0f - ca) * gr : cr * env + (1.0f - cr) * gr;
            const float g = dbToLin(makeup - env); l[i] *= g; r[i] *= g;
        }
    }
    float grDb() const { return env; }
private:
    double fs = 48000.0; float thresh = -18, ratio_ = 3, makeup = 0, ca = 0.99f, cr = 0.999f, env = 0.0f, pk = 0.0f, pd = 0.998f;
};

// ------------------------------------------------------------------ de-esser
class DeEsser
{
public:
    void prepare(double sr) { fs = sr; det.reset(); app.reset(); env = 0.0f; rel = std::exp(-1.0f / (0.030f * (float) fs)); }
    void set(float f, float thr, float amountPct)
    {
        if (f != freq) { freq = f; det.bandpass(fs, f, 1.4); app.bandpass(fs, f, 1.4); }
        thresh = thr; maxGr = 14.0f * amountPct * 0.01f;
    }
    void process(float* l, float* r, int n)
    {
        for (int i = 0; i < n; ++i)
        {
            const float sc = std::fabs(det.process(0, 0.5f * (l[i] + r[i])));
            env = sc > env ? sc : env * rel;
            const float over = linToDb(env) - thresh;
            const float gr = over > 0.0f ? std::min(maxGr, over * 0.75f) : 0.0f;
            const float g = dbToLin(-gr);
            const float bl = app.process(0, l[i]), br = app.process(1, r[i]);
            l[i] -= (1.0f - g) * bl; r[i] -= (1.0f - g) * br;
        }
    }
private:
    double fs = 48000.0; Biquad det, app; float freq = -1, thresh = -28, maxGr = 7, env = 0, rel = 0.99f;
};

// ------------------------------------------------------------------------- EQ
class EqFx
{
public:
    void prepare(double sr) { fs = sr; for (auto& b : bq) b.reset(); last = Params(); first = true; }
    void set(const Params& p)
    {
        if (!first && p.eqLowCut == last.eqLowCut && p.eqLowG == last.eqLowG && p.eqM1F == last.eqM1F && p.eqM1G == last.eqM1G
            && p.eqM2F == last.eqM2F && p.eqM2G == last.eqM2G && p.eqHiG == last.eqHiG) return;
        first = false; last = p;
        bq[0].highpass(fs, std::max(20.0f, p.eqLowCut), 0.7071);
        bq[1].lowShelf(fs, 120.0, p.eqLowG);
        bq[2].peaking(fs, p.eqM1F, 1.0, p.eqM1G);
        bq[3].peaking(fs, p.eqM2F, 1.0, p.eqM2G);
        bq[4].highShelf(fs, std::min(10000.0, fs * 0.45), p.eqHiG);
    }
    void process(float* l, float* r, int n)
    {
        for (int i = 0; i < n; ++i) { float a = l[i], b = r[i]; for (auto& q : bq) { a = q.process(0, a); b = q.process(1, b); } l[i] = a; r[i] = b; }
    }
private:
    double fs = 48000.0; std::array<Biquad, 5> bq; Params last; bool first = true;
};

// ----------------------------------------------- soft clipper (1st-order ADAA)
class Clipper
{
public:
    void prepare(double) { u1[0] = u1[1] = 0.0f; }
    void set(float driveDb, float ceilDb) { drive = dbToLin(driveDb); ceil = dbToLin(ceilDb); }
    void process(float* l, float* r, int n)
    {
        for (int i = 0; i < n; ++i) { l[i] = ceil * adaa(l[i] * drive / ceil, 0); r[i] = ceil * adaa(r[i] * drive / ceil, 1); }
    }
private:
    static inline float F(float u) { const float a = std::fabs(u); return a > 15.0f ? a - 0.6931472f : std::log(std::cosh(u)); }
    inline float adaa(float u, int c)
    {
        const float du = u - u1[c]; float y;
        if (std::fabs(du) < 1.0e-4f) y = std::tanh(0.5f * (u + u1[c])); else y = (F(u) - F(u1[c])) / du;
        u1[c] = u; return y;
    }
    float drive = 1.4f, ceil = 0.89f, u1[2] = {0, 0};
};

// ------------------------------------------------ look-ahead brickwall limiter
class Limiter
{
public:
    void prepare(double sr)
    {
        fs = sr; N = std::max(8, (int) std::lround(0.0007 * fs));
        dl.assign((size_t) (N + 1), 0.0f); dr = dl; mg.assign((size_t) (N + 1), 1.0f); pk.assign((size_t) (N + 1), 0.0f);
        sm.assign((size_t) (N + 1), 1.0f); pos = 0; rel = 1.0f; run = 1.0f * (float) (N + 1);
    }
    int latency() const { return N; }
    void set(float ceilDb, float relMs) { ceil = dbToLin(ceilDb); rc = std::exp(-1.0f / (std::max(5.0f, relMs) * 0.001f * (float) fs)); }
    void process(float* l, float* r, int n)
    {
        for (int i = 0; i < n; ++i)
        {
            const size_t p = (size_t) pos;
            dl[p] = l[i]; dr[p] = r[i]; pk[p] = std::max(std::fabs(l[i]), std::fabs(r[i]));
            // min of required gain over the last N+1 samples
            float peak = 0.0f; for (int k = 0; k <= N; ++k) peak = std::max(peak, pk[(size_t) k]);
            const float m = peak > ceil ? ceil / peak : 1.0f;
            rel = m < rel ? m : rc * rel + (1.0f - rc) * m;          // release (never above m)
            rel = std::min(rel, m);
            run += rel - sm[p]; sm[p] = rel;                           // running mean over N+1 values
            const float g = run / (float) (N + 1);
            const size_t o = (size_t) ((pos + 1) % (N + 1));          // oldest sample = delayed by N
            l[i] = dl[o] * g; r[i] = dr[o] * g;
            pos = (pos + 1) % (N + 1);
        }
    }
private:
    double fs = 48000.0; int N = 34, pos = 0; float ceil = 0.89f, rc = 0.999f, rel = 1.0f, run = 35.0f;
    std::vector<float> dl, dr, mg, pk, sm;
};

// --------------------------------------------------------- stereo delay (FD2 style)
class DelayFx
{
public:
    void prepare(double sr)
    {
        fs = sr; sz = 1; while (sz < (int) (fs * 2.7)) sz <<= 1; mask = sz - 1;
        bl.assign((size_t) sz, 0.0f); br = bl; w = 0; lpL = lpR = 0.0f; tS = oS = -1.0; wetG = 0.0f;
    }
    void set(const Params& p)
    {
        pan = p.dlyPan * 0.01f; mode = p.dlyMode; fb = std::min(0.95f, std::max(0.0f, p.dlyFb * 0.01f)); vol = p.dlyVol * 0.01f;
        a = std::exp(-2.0f * (float) kPi * std::min(p.dlyCut, (float) (fs * 0.45)) / (float) fs); dryG = p.dlyDry * 0.01f;
        tT = std::max(1.0, std::min(2000.0, (double) p.dlyTime)) * 0.001 * fs; oT = std::max(-500.0, std::min(500.0, (double) p.dlyOff)) * 0.001 * fs;
        if (tS < 0) { tS = tT; oS = oT; }
    }
    void process(float* l, float* r, int n)
    {
        const float gl = std::cos((pan + 1.0f) * 0.7853982f) * 1.4142136f, gr = std::sin((pan + 1.0f) * 0.7853982f) * 1.4142136f;
        const double sc = 1.0 - std::exp(-1.0 / (0.05 * fs)); const float sgn = mode == 1 ? -1.0f : 1.0f;
        for (int i = 0; i < n; ++i)
        {
            tS += (tT - tS) * sc; oS += (oT - oS) * sc;
            const double tl = tS, tr = std::max(1.0, std::min((double) (sz - 8), tS + oS));
            const float oL = rd(bl, tl), oR = rd(br, tr);
            const float fL = mode == 2 ? oR : oL, fR = mode == 2 ? oL : oR;
            lpL = (1.0f - a) * fL + a * lpL; lpR = (1.0f - a) * fR + a * lpR;
            const float mono = 0.5f * (l[i] + r[i]) * vol; float inL, inR;
            if (mode == 2) { inL = pan <= 0.0f ? mono : 0.0f; inR = pan > 0.0f ? mono : 0.0f; } else { inL = mono * gl; inR = mono * gr; }
            bl[(size_t) w] = inL + sgn * fb * lpL; br[(size_t) w] = inR + sgn * fb * lpR;
            l[i] = l[i] * dryG + oL; r[i] = r[i] * dryG + oR;
            w = (w + 1) & mask;
        }
    }
private:
    float rd(const std::vector<float>& b, double d) const
    {
        const double pos = (double) w - d; const double fl = std::floor(pos); const int i1 = (int) fl; const float f = (float) (pos - fl);
        const float y0 = b[(size_t) ((i1 - 1) & mask)], y1 = b[(size_t) (i1 & mask)], y2 = b[(size_t) ((i1 + 1) & mask)], y3 = b[(size_t) ((i1 + 2) & mask)];
        return ((( 0.5f * (y3 - y0) + 1.5f * (y1 - y2)) * f + (y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3)) * f + 0.5f * (y2 - y0)) * f + y1;
    }
    double fs = 48000.0, tT = 14400.0, oT = 0.0, tS = -1.0, oS = -1.0; int sz = 1, mask = 0, w = 0, mode = 2;
    float pan = 0, fb = 0.35f, vol = 0.7f, a = 0.5f, dryG = 1.0f, lpL = 0, lpR = 0, wetG = 0;
    std::vector<float> bl, br;
};

// ------------------------------------------- repeat the last N seconds (<= 2 s)
class Repeater
{
public:
    void prepare(double sr)
    {
        fs = sr; cap = (int) (2.0 * fs) + 8; rsz = 1; while (rsz < cap + 64) rsz <<= 1; rmask = rsz - 1;
        rl.assign((size_t) rsz, 0.0f); rr = rl; cl.assign((size_t) cap + 8, 0.0f); cr = cl; w = 0; state = 0; gain = 0.0f;
        fadeStep = (float) (1.0 / (0.008 * fs));
    }
    void set(const Params& p) { len = std::max(0.1f, std::min(2.0f, p.repLen)); speed = std::max(0.25f, std::min(4.0f, p.repSpeed)); count = std::max(1, std::min(32, p.repCount)); wet = p.repWet * 0.01f; }
    void trigger()
    {
        capLen = std::min((int) std::lround(len * fs), cap); if (capLen < 64) return;
        for (int i = 0; i < capLen; ++i) { const size_t k = (size_t) ((w - capLen + i) & rmask); cl[(size_t) i] = rl[k]; cr[(size_t) i] = rr[k]; }
        pos = 0.0; loopsLeft = count; state = 1;
    }
    void stop() { if (state == 1) state = 2; }
    bool active() const { return state != 0; }
    void write(const float* l, const float* r, int n) { for (int i = 0; i < n; ++i) { rl[(size_t) w] = l[i]; rr[(size_t) w] = r[i]; w = (w + 1) & rmask; } }
    // adds the playback to l/r (call after write() of the same block)
    void renderAdd(float* l, float* r, int n)
    {
        if (state == 0) return;
        const float F = (float) std::min(0.004 * fs, capLen * 0.25);
        for (int i = 0; i < n && state != 0; ++i)
        {
            const float target = state == 1 ? 1.0f : 0.0f;
            gain += std::max(-fadeStep, std::min(fadeStep, target - gain));
            const int i0 = (int) pos; const float f = (float) (pos - i0); const int i1 = std::min(i0 + 1, capLen - 1);
            float w0 = 1.0f; const float p = (float) pos;
            if (p < F) { const float u = p / F; w0 = 0.5f - 0.5f * std::cos(u * 3.14159265f); }
            else if (p > (float) capLen - F) { const float u = ((float) capLen - p) / F; w0 = 0.5f - 0.5f * std::cos(std::max(0.0f, u) * 3.14159265f); }
            const float sl = cl[(size_t) i0] + f * (cl[(size_t) i1] - cl[(size_t) i0]), sr = cr[(size_t) i0] + f * (cr[(size_t) i1] - cr[(size_t) i0]);
            l[i] += sl * w0 * gain * wet; r[i] += sr * w0 * gain * wet;
            pos += speed;
            if (pos >= (double) capLen) { pos -= (double) capLen; if (--loopsLeft <= 0 && state == 1) state = 2; }
            if (state == 2 && gain <= 0.0f) state = 0;
        }
    }
private:
    double fs = 48000.0, pos = 0.0; int cap = 0, rsz = 1, rmask = 0, w = 0, state = 0, capLen = 0, loopsLeft = 0, count = 3;
    float len = 1.0f, speed = 1.0f, wet = 0.8f, gain = 0.0f, fadeStep = 0.01f; std::vector<float> rl, rr, cl, cr;
};

// ------------------------------------------------------------ algorithmic reverb
class Reverb
{
public:
    static constexpr int N = 8, NAP = 4;
    void prepare(double sr)
    {
        fs = sr; const double k = fs / 44100.0;
        static const int base[N] = {1087, 1223, 1361, 1499, 1609, 1747, 1879, 1993};
        for (int i = 0; i < N; ++i) { baseLen[i] = base[i] * k; int s = 1; while (s < (int) (baseLen[i] * 2.1 + 64)) s <<= 1; ln[i].assign((size_t) s, 0.0f); lmask[i] = s - 1; lp[i] = 0.0f; cur[i] = baseLen[i]; ph[i] = i * 0.7; }
        static const int apb[NAP] = {142, 107, 379, 277};
        for (int i = 0; i < NAP; ++i) { apLen[i] = (int) (apb[i] * k); apBuf[i].assign((size_t) apLen[i] + 1, 0.0f); apPos[i] = 0; }
        psz = 1; while (psz < (int) (fs * 0.4)) psz <<= 1; pmask = psz - 1; pbuf.assign((size_t) psz, 0.0f); pw = 0; w = 0;
        hp.reset(); lpf.reset(); for (auto& b : col) b.reset();
        first = true;
    }
    void set(const Params& p)
    {
        const float scale = 0.35f + 1.65f * std::max(0.0f, std::min(100.0f, p.rvSize)) * 0.01f;
        const double decay = std::max(0.2, (double) p.rvDecay);
        for (int i = 0; i < N; ++i) { tgt[i] = baseLen[i] * scale; g[i] = (float) std::pow(10.0, -3.0 * tgt[i] / (fs * decay)); }
        { // high damping: decay time at the damping frequency is half of the low-frequency decay
          double mean = 0.0; for (int i = 0; i < N; ++i) mean += tgt[i]; mean /= N;
          const double aDb = 12.0 / (fs / mean), q = std::pow(10.0, aDb / 10.0) - 1.0;
          const double fd = std::min((double) p.rvDamp, fs * 0.45), fc = std::min(fs * 0.45, fd / std::sqrt(std::max(q, 1.0e-6)));
          damp = (float) std::exp(-2.0 * kPi * fc / fs); }
        apG = 0.75f * std::max(0.0f, std::min(100.0f, p.rvDiff)) * 0.01f;
        preS = std::max(0.0, std::min(300.0, (double) p.rvPre)) * 0.001 * fs;
        if (first || p.rvLowCut != lastLC) hp.highpass(fs, std::max(20.0f, p.rvLowCut), 0.7071);
        if (first || p.rvHighCut != lastHC) lpf.lowpass(fs, std::min(p.rvHighCut, (float) (fs * 0.45)), 0.7071);
        if (first || p.rvColor != lastCol)
        {
            for (auto& b : col) { b.b0 = 1; b.b1 = b.b2 = b.a1 = b.a2 = 0; }
            if (p.rvColor == 1) { col[0].lowShelf(fs, 250.0, 2.5); col[1].highShelf(fs, 5000.0, -2.5); }
            else if (p.rvColor == 2) { col[1].highShelf(fs, 4000.0, 3.0); }
            else if (p.rvColor == 3) { col[1].highShelf(fs, 3000.0, -4.0); }
        }
        lastLC = p.rvLowCut; lastHC = p.rvHighCut; lastCol = p.rvColor; first = false;
    }
    // reads inL/inR (not modified), writes the wet signal to wl/wr
    void processWet(const float* inL, const float* inR, float* wl, float* wr, int n)
    {
        const float lenC = 1.0f - std::exp(-1.0f / (0.05f * (float) fs));
        for (int i = 0; i < n; ++i)
        {
            const float mono = 0.5f * (inL[i] + inR[i]);
            pbuf[(size_t) pw] = mono;
            const double pp = (double) pw - preS; const double fl = std::floor(pp); const int i0 = (int) fl; const float f = (float) (pp - fl);
            float x = pbuf[(size_t) (i0 & pmask)] + f * (pbuf[(size_t) ((i0 + 1) & pmask)] - pbuf[(size_t) (i0 & pmask)]);
            pw = (pw + 1) & pmask;
            x = lpf.process(0, hp.process(0, x));
            for (int a = 0; a < NAP; ++a) { const size_t pz = (size_t) apPos[a]; const float d = apBuf[a][pz]; const float v = x - apG * d; apBuf[a][pz] = v; x = d + apG * v; apPos[a] = (apPos[a] + 1) % (apLen[a] + 1); }
            float v[N]; float sum = 0.0f;
            for (int j = 0; j < N; ++j)
            {
                cur[j] += (tgt[j] - cur[j]) * lenC; ph[j] += 6.2831853 * (0.17 + 0.061 * j) / fs; if (ph[j] > 6.2831853) ph[j] -= 6.2831853;
                const double d = cur[j] + 4.0 * (fs / 44100.0) * std::sin(ph[j]);
                const double pos = (double) w - d; const double fl2 = std::floor(pos); const int k0 = (int) fl2; const float fr = (float) (pos - fl2);
                const float y = ln[j][(size_t) (k0 & lmask[j])] + fr * (ln[j][(size_t) ((k0 + 1) & lmask[j])] - ln[j][(size_t) (k0 & lmask[j])]);
                float z = y * g[j]; lp[j] = (1.0f - damp) * z + damp * lp[j]; v[j] = lp[j]; sum += v[j];
            }
            const float s2 = sum * (2.0f / (float) N);
            for (int j = 0; j < N; ++j) ln[j][(size_t) w & (size_t) lmask[j]] = (v[j] - s2) + x * 0.35f;
            float oL = (v[0] - v[1] + v[2] - v[3] + v[4] - v[5] + v[6] - v[7]) * outScale, oR = (v[0] + v[1] - v[2] - v[3] + v[4] + v[5] - v[6] - v[7]) * outScale;
            oL = col[1].process(0, col[0].process(0, oL)); oR = col[1].process(1, col[0].process(1, oR));
            wl[i] = oL; wr[i] = oR; w = (w + 1) & 0x3fffffff;
        }
    }
    float outScale = 0.5f;
private:
    double fs = 48000.0, baseLen[N] = {}, tgt[N] = {}, cur[N] = {}, ph[N] = {}, preS = 1000.0; int lmask[N] = {}, apLen[NAP] = {}, apPos[NAP] = {}, psz = 1, pmask = 0, pw = 0, w = 0, lastCol = -1;
    float g[N] = {}, lp[N] = {}, damp = 0.5f, apG = 0.75f, lastLC = -1, lastHC = -1; bool first = true;
    std::vector<float> ln[N], apBuf[NAP], pbuf; Biquad hp, lpf; std::array<Biquad, 2> col;
};

// --------------------------------------------------------------- whole chain
class Chain
{
public:
    void prepare(double sr)
    {
        fs = sr; tune.prepare(fs, 2); pre.prepare(fs); comp.prepare(fs); ds.prepare(fs); eq.prepare(fs); clip.prepare(fs); lim.prepare(fs);
        dly.prepare(fs); rep.prepare(fs); rv.prepare(fs);
        for (Fade* f : {&fPre, &fTune, &fComp, &fDs, &fEq, &fClip, &fLim, &fDly, &fRv}) { f->prepare(fs); f->init = false; }
        Params d; dly.set(d); rv.set(d);
    }
    void process(float* l, float* r, int n, const Params& p)
    {
        for (int off = 0; off < n; off += BL) proc(l + off, r + off, std::min(BL, n - off), p);
    }
    int limiterLatency() const { return lim.latency(); }
    impro::Engine& engine() { return tune; }
private:
    static constexpr int BL = 256;
    template <class F> void bypassable(Fade& f, bool on, float* l, float* r, int n, F&& fn)
    {
        f.set(on);
        if (f.settledOff()) return;
        if (f.settledOn()) { fn(l, r, n); return; }
        float a[BL], b[BL]; std::memcpy(a, l, sizeof(float) * (size_t) n); std::memcpy(b, r, sizeof(float) * (size_t) n);
        fn(a, b, n);
        for (int i = 0; i < n; ++i) { const float m = f.next(); l[i] += (a[i] - l[i]) * m; r[i] += (b[i] - r[i]) * m; }
    }
    void proc(float* l, float* r, int n, const Params& p)
    {
        pre.set(p.preThresh, p.preRatio, p.preAtt, p.preRel, p.preMakeup);
        bypassable(fPre, p.preOn, l, r, n, [&](float* a, float* b, int k) { pre.process(a, b, k); });
        tune.setParams(p.maqam, p.tonic, p.oriental); tune.setEasternRetuneMs(p.retuneMs); tune.setRegister(p.layer);
        bypassable(fTune, p.tuneOn, l, r, n, [&](float* a, float* b, int k) { float* c[2] = {a, b}; tune.process(c, 2, k); });
        comp.set(p.compThresh, p.compRatio, p.compAtt, p.compRel, p.compMakeup);
        bypassable(fComp, p.compOn, l, r, n, [&](float* a, float* b, int k) { comp.process(a, b, k); });
        ds.set(p.dsFreq, p.dsThresh, p.dsAmount);
        bypassable(fDs, p.dsOn, l, r, n, [&](float* a, float* b, int k) { ds.process(a, b, k); });
        eq.set(p);
        bypassable(fEq, p.eqOn, l, r, n, [&](float* a, float* b, int k) { eq.process(a, b, k); });
        clip.set(p.clipDrive, p.clipCeil);
        bypassable(fClip, p.clipOn, l, r, n, [&](float* a, float* b, int k) { clip.process(a, b, k); });

        std::memcpy(sendL, l, sizeof(float) * (size_t) n); std::memcpy(sendR, r, sizeof(float) * (size_t) n);   // vocal tap for Send mode
        rep.set(p); if (p.repTrig) rep.trigger(); if (p.repStop) rep.stop();
        rep.write(l, r, n);
        dly.set(p);
        bypassable(fDly, p.dlyOn, l, r, n, [&](float* a, float* b, int k) { dly.process(a, b, k); });
        rep.renderAdd(l, r, n);

        rv.set(p);
        const bool send = p.rvMode == 1; const float dry = p.rvDry * 0.01f, wet = p.rvWet * 0.01f;
        bypassable(fRv, p.rvOn, l, r, n, [&](float* a, float* b, int k)
        {
            float wl[BL], wr[BL];
            if (send) { rv.processWet(sendL, sendR, wl, wr, k); for (int i = 0; i < k; ++i) { a[i] += wl[i] * wet; b[i] += wr[i] * wet; } }
            else      { rv.processWet(a, b, wl, wr, k); for (int i = 0; i < k; ++i) { a[i] = a[i] * dry + wl[i] * wet; b[i] = b[i] * dry + wr[i] * wet; } }
        });
        lim.set(p.limCeil, p.limRel);
        bypassable(fLim, p.limOn, l, r, n, [&](float* a, float* b, int k) { lim.process(a, b, k); });
    }
    double fs = 48000.0; impro::Engine tune; Compressor pre, comp; DeEsser ds; EqFx eq; Clipper clip; Limiter lim; DelayFx dly; Repeater rep; Reverb rv;
    Fade fPre, fTune, fComp, fDs, fEq, fClip, fLim, fDly, fRv; float sendL[BL], sendR[BL];
};
} // namespace impro

#ifndef IMPRO_ENGINE_ONLY
#include <JuceHeader.h>

// ---- parameter tables (ids are identical to the field names in impro::Params) ----
struct FloatParamDef { const char* id; const char* name; float lo, hi, def, skew; };
static const FloatParamDef kFloatParams[] = {
    {"retuneMs","Oriental Retune (ms)",1,400,20,0.5f},
    {"preThresh","Threshold",-60,0,-24,1},{"preRatio","Ratio",1,20,1.8f,0.5f},{"preAtt","Attack",0.1f,200,20,0.5f},{"preRel","Release",5,1500,200,0.5f},{"preMakeup","Makeup",-12,24,0,1},
    {"compThresh","Threshold",-60,0,-18,1},{"compRatio","Ratio",1,20,3,0.5f},{"compAtt","Attack",0.1f,200,8,0.5f},{"compRel","Release",5,1500,100,0.5f},{"compMakeup","Makeup",-12,24,3,1},
    {"dsFreq","Frequency",2000,12000,6500,0.5f},{"dsThresh","Threshold",-60,0,-28,1},{"dsAmount","Amount",0,100,50,1},
    {"eqLowCut","Low Cut",20,500,80,0.5f},{"eqLowG","Low",-15,15,0,1},{"eqM1F","Mid 1 Hz",80,2000,350,0.5f},{"eqM1G","Mid 1 dB",-15,15,-1.5f,1},
    {"eqM2F","Mid 2 Hz",800,10000,3000,0.5f},{"eqM2G","Mid 2 dB",-15,15,1.5f,1},{"eqHiG","High",-15,15,2,1},
    {"clipDrive","Drive",0,24,3,1},{"clipCeil","Ceiling",-24,0,-1,1},
    {"limCeil","Ceiling",-24,0,-1,1},{"limRel","Release",5,1000,80,0.5f},
    {"dlyPan","Pan",-100,100,0,1},{"dlyVol","Volume",0,150,70,1},{"dlyFb","Feedback",0,95,35,1},{"dlyCut","Fb Cut",200,18000,5000,0.4f},
    {"dlyTime","Time (ms)",1,2000,300,0.5f},{"dlyOff","Offset (ms)",-500,500,0,1},{"dlyDry","Dry",0,150,100,1},
    {"repLen","Capture (s)",0.1f,2.0f,1.0f,1},{"repSpeed","Speed",0.25f,4.0f,1.0f,0.6f},{"repWet","Wet",0,150,80,1},
    {"rvLowCut","Low Cut",20,600,75,0.5f},{"rvHighCut","High Cut",500,18000,4000,0.5f},{"rvPre","Pre-delay (ms)",0,300,22,0.6f},
    {"rvSize","Room Size",0,100,40,1},{"rvDiff","Diffusion",0,100,100,1},{"rvDecay","Decay (s)",0.2f,20,5,0.5f},
    {"rvDamp","High Damping",500,18000,4000,0.4f},{"rvDry","Dry",0,100,100,1},{"rvWet","Reverb",0,100,20,1}
};
struct BoolParamDef { const char* id; const char* name; bool def; };
static const BoolParamDef kBoolParams[] = {
    {"oriental","Oriental",false},{"tuneOn","Impro-Tune",true},{"preOn","Pre-Comp",true},{"compOn","Compressor",true},{"dsOn","De-Esser",true},
    {"eqOn","EQ",true},{"clipOn","Clipper",true},{"limOn","Limiter",true},{"dlyOn","Delay",true},{"rvOn","Reverb",true}
};
#define IMPRO_FLOAT_FIELDS(X) X(retuneMs) X(preThresh) X(preRatio) X(preAtt) X(preRel) X(preMakeup) X(compThresh) X(compRatio) X(compAtt) X(compRel) X(compMakeup) \
    X(dsFreq) X(dsThresh) X(dsAmount) X(eqLowCut) X(eqLowG) X(eqM1F) X(eqM1G) X(eqM2F) X(eqM2G) X(eqHiG) X(clipDrive) X(clipCeil) X(limCeil) X(limRel) \
    X(dlyPan) X(dlyVol) X(dlyFb) X(dlyCut) X(dlyTime) X(dlyOff) X(dlyDry) X(repLen) X(repSpeed) X(repWet) X(rvLowCut) X(rvHighCut) X(rvPre) X(rvSize) X(rvDiff) \
    X(rvDecay) X(rvDamp) X(rvDry) X(rvWet)
#define IMPRO_BOOL_FIELDS(X) X(oriental) X(tuneOn) X(preOn) X(compOn) X(dsOn) X(eqOn) X(clipOn) X(limOn) X(dlyOn) X(rvOn)
#define IMPRO_INT_FIELDS(X) X(maqam) X(tonic) X(layer) X(dlyMode) X(rvColor) X(rvMode) X(repCount)

class ImproTuneAudioProcessor final : public juce::AudioProcessor
{
public:
    juce::AudioProcessorValueTreeState state;
    static juce::AudioProcessorValueTreeState::ParameterLayout makeParams()
    {
        juce::StringArray maqams {"Rast","Bayati","Hijaz","Hijazkar","Kurd","Nahawand","Ajam","Sikah","Saba","Huzam","Nikriz","Nawa Athar","Suznak","Jiharkah","Farahfaza","Pentatonic Minor","Pentatonic Major"};
        juce::StringArray tonics {"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
        juce::AudioProcessorValueTreeState::ParameterLayout p;
        p.add(std::make_unique<juce::AudioParameterChoice>("maqam","Maqam",maqams,0));
        p.add(std::make_unique<juce::AudioParameterChoice>("tonic","Tonic",tonics,0));
        p.add(std::make_unique<juce::AudioParameterChoice>("layer","Layer",juce::StringArray{"Auto","Layer 1 (Low)","Layer 2 (Mid)","Layer 3 (High)"},0));
        p.add(std::make_unique<juce::AudioParameterChoice>("dlyMode","Delay Mode",juce::StringArray{"Normal","Invert","Ping Pong"},2));
        p.add(std::make_unique<juce::AudioParameterChoice>("rvColor","Reverb Color",juce::StringArray{"Flat","Warm","Bright","Dark"},0));
        p.add(std::make_unique<juce::AudioParameterChoice>("rvMode","Reverb Mode",juce::StringArray{"Insert","Send"},0));
        p.add(std::make_unique<juce::AudioParameterInt>("repCount","Number of Repeats",1,16,3));
        for (const auto& b : kBoolParams) p.add(std::make_unique<juce::AudioParameterBool>(b.id, b.name, b.def));
        for (const auto& f : kFloatParams) p.add(std::make_unique<juce::AudioParameterFloat>(f.id, f.name, juce::NormalisableRange<float>(f.lo, f.hi, 0.0f, f.skew), f.def));
        return p;
    }

    ImproTuneAudioProcessor() : AudioProcessor(BusesProperties().withInput("Input",juce::AudioChannelSet::stereo(),true).withOutput("Output",juce::AudioChannelSet::stereo(),true)), state(*this,nullptr,"STATE",makeParams())
    {
#define IMPRO_BIND(n) pt_##n = state.getRawParameterValue(#n);
        IMPRO_FLOAT_FIELDS(IMPRO_BIND) IMPRO_BOOL_FIELDS(IMPRO_BIND) IMPRO_INT_FIELDS(IMPRO_BIND)
#undef IMPRO_BIND
    }
    const juce::String getName() const override { return "Impro-Tune"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 6.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int,const juce::String&) override {}
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;
    void prepareToPlay(double sampleRate,int) override { chain.prepare(sampleRate); }
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& l) const override
    {
        auto in=l.getMainInputChannelSet(), out=l.getMainOutputChannelSet();
        return (in==juce::AudioChannelSet::mono() || in==juce::AudioChannelSet::stereo()) && out==juce::AudioChannelSet::stereo();
    }
    void processBlock(juce::AudioBuffer<float>& b,juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        const int n=b.getNumSamples(), chans=b.getNumChannels();
        if(chans<2||n<1) return;
        if(getTotalNumInputChannels()==1) b.copyFrom(1,0,b,0,0,n);
        impro::Params p;
#define IMPRO_LOAD_F(n) p.n = pt_##n->load();
#define IMPRO_LOAD_B(n) p.n = pt_##n->load() > 0.5f;
#define IMPRO_LOAD_I(n) p.n = (int) pt_##n->load();
        IMPRO_FLOAT_FIELDS(IMPRO_LOAD_F) IMPRO_BOOL_FIELDS(IMPRO_LOAD_B) IMPRO_INT_FIELDS(IMPRO_LOAD_I)
#undef IMPRO_LOAD_F
#undef IMPRO_LOAD_B
#undef IMPRO_LOAD_I
        p.repTrig = trigFlag.exchange(false); p.repStop = stopFlag.exchange(false);
        chain.process(b.getWritePointer(0), b.getWritePointer(1), n, p);
    }
    void requestRepeat() { trigFlag.store(true); }
    void requestStopRepeat() { stopFlag.store(true); }
    void getStateInformation(juce::MemoryBlock& d) override { auto x=state.copyState().createXml(); copyXmlToBinary(*x,d); }
    void setStateInformation(const void* d,int n) override { std::unique_ptr<juce::XmlElement>x(getXmlFromBinary(d,n)); if(x)state.replaceState(juce::ValueTree::fromXml(*x)); }
private:
    impro::Chain chain;
    std::atomic<bool> trigFlag{false}, stopFlag{false};
#define IMPRO_DECL(n) std::atomic<float>* pt_##n = nullptr;
    IMPRO_FLOAT_FIELDS(IMPRO_DECL) IMPRO_BOOL_FIELDS(IMPRO_DECL) IMPRO_INT_FIELDS(IMPRO_DECL)
#undef IMPRO_DECL
};

static const unsigned char kBackgroundJpg[] = {
255,216,255,224,0,16,74,70,73,70,0,1,1,0,0,1,0,1,0,0,255,219,0,67,0,4,3,3,3,3,2,4,
3,3,3,4,4,4,5,6,10,6,6,5,5,6,12,8,9,7,10,14,12,15,14,14,12,13,13,15,17,22,19,15,
16,21,17,13,13,19,26,19,21,23,24,25,25,25,15,18,27,29,27,24,29,22,24,25,24,255,219,0,67,1,4,4,
4,6,5,6,11,6,6,11,24,16,13,16,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,
24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,255,192,
0,17,8,2,180,4,116,3,1,17,0,2,17,1,3,17,1,255,196,0,29,0,1,0,2,3,1,1,1,1,0,0,
0,0,0,0,0,0,0,1,2,3,4,5,6,7,8,9,255,196,0,99,16,0,1,3,2,4,2,4,7,9,9,14,
3,6,5,0,11,1,0,2,3,4,17,5,6,18,33,49,65,7,19,81,97,20,34,113,129,145,147,209,8,21,23,50,
82,146,161,177,210,22,35,66,84,85,114,130,178,193,36,51,52,53,67,68,69,83,98,115,131,162,194,225,37,99,100,116,
132,148,179,211,240,9,38,54,163,195,39,241,24,55,70,86,101,149,117,133,226,255,196,0,28,1,1,1,0,2,3,1,
1,0,0,0,0,0,0,0,0,0,0,1,2,3,4,5,6,7,8,255,196,0,82,17,0,2,1,2,2,3,10,9,
10,3,7,3,3,4,3,1,0,1,2,3,17,4,5,18,33,49,6,7,65,81,82,97,113,145,161,209,19,20,21,34,
83,129,146,177,193,22,23,50,66,84,162,178,210,225,240,35,98,114,36,51,52,67,68,130,194,99,115,241,37,53,226,38,
39,131,147,54,55,195,179,255,218,0,12,3,1,0,2,17,3,17,0,63,0,254,127,160,23,64,78,246,64,69,208,4,
1,0,221,0,243,160,23,64,16,4,1,0,64,47,222,128,32,8,2,1,186,0,128,92,160,8,2,0,128,32,30,116,
3,206,128,32,27,160,8,2,0,128,32,8,2,0,128,32,8,2,0,128,157,208,15,58,2,60,232,7,157,0,221,1,
55,217,1,27,160,27,247,160,8,6,232,9,186,1,186,0,128,139,148,1,1,33,0,244,160,33,0,221,1,40,6,225,
0,243,148,2,229,0,185,64,46,128,92,217,11,113,114,130,226,229,5,197,202,11,139,236,130,228,221,66,220,93,44,46,
46,150,23,4,158,212,32,185,84,17,114,128,92,160,185,23,61,168,66,110,128,93,1,8,9,64,16,4,2,232,2,1,
186,1,186,2,16,4,1,1,40,8,64,74,1,202,232,5,141,144,13,208,0,55,64,77,138,1,98,128,139,20,3,116,
1,1,8,2,1,231,64,16,4,1,0,64,74,0,128,132,1,0,64,46,128,32,8,2,0,128,32,8,2,0,128,32,
8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,1,178,0,128,32,8,2,0,128,32,
8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,
0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,114,64,16,19,201,1,28,144,4,2,
200,2,2,80,16,128,148,3,154,0,128,32,28,144,4,40,183,52,22,22,65,97,100,22,22,40,44,16,129,10,56,160,
22,64,44,128,89,0,177,178,1,100,33,8,2,0,128,155,32,8,5,144,2,59,144,11,30,196,2,214,64,44,128,155,
110,128,105,40,8,178,1,100,1,0,178,2,193,168,11,6,18,80,19,213,148,4,245,71,177,0,49,148,3,69,130,1,
160,242,10,2,164,42,8,35,185,1,91,119,160,33,1,8,2,0,128,32,28,208,4,3,206,128,32,8,2,0,128,32,
8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,5,208,4,1,0,64,
16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,
1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,8,2,0,128,159,165,1,8,7,52,0,113,64,74,0,
128,89,1,54,64,0,64,77,188,232,8,33,1,22,64,44,128,89,1,54,64,69,144,11,32,8,8,64,79,36,1,1,
54,64,0,64,78,146,128,184,140,145,117,12,137,49,20,185,108,4,69,75,139,2,194,151,22,40,70,246,65,98,52,247,
43,113,162,72,111,114,151,50,80,26,10,151,46,129,58,18,229,208,26,10,92,104,17,164,171,114,104,13,6,233,114,232,
13,9,114,104,17,164,165,204,116,69,149,185,141,134,158,196,37,137,208,130,196,232,190,200,44,79,87,220,130,196,245,101,
82,14,172,158,1,66,216,22,0,55,217,8,75,99,212,77,129,42,131,32,167,119,54,159,66,0,232,28,209,114,210,60,
200,12,70,52,5,75,59,16,21,178,2,64,64,102,134,55,74,240,198,52,185,196,128,26,209,114,73,224,7,122,3,220,
80,116,63,210,150,35,33,101,15,70,249,182,119,91,85,155,131,212,13,187,110,88,2,3,208,83,123,155,250,119,168,112,
17,116,73,155,44,121,190,132,176,122,92,66,3,181,71,238,82,233,246,174,14,187,224,199,21,167,96,4,151,85,203,4,
1,160,113,39,92,130,195,188,160,51,101,175,114,71,77,249,191,15,56,134,11,150,240,185,40,196,210,211,245,238,198,169,
109,174,55,150,60,13,47,55,179,129,23,224,80,29,241,238,26,233,172,84,67,6,33,85,147,176,233,39,144,69,19,42,
177,166,130,247,145,112,214,134,176,146,109,200,32,54,113,175,112,183,73,249,95,47,212,227,121,159,57,228,76,47,15,166,
141,243,79,60,149,149,47,17,177,130,238,115,173,7,0,63,98,3,145,95,238,55,233,37,157,25,77,157,50,214,37,131,
230,152,98,141,149,30,3,133,178,161,149,50,66,225,171,172,99,38,141,154,182,177,210,55,32,236,15,4,15,81,249,226,
120,93,19,220,199,180,181,205,36,22,184,88,130,56,130,57,20,6,187,130,2,133,1,8,2,0,128,32,8,2,0,128,
32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,
2,0,128,32,8,2,0,128,32,8,2,0,128,32,37,1,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,
7,36,1,0,64,16,4,1,0,64,16,4,1,0,178,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,
144,128,144,59,80,19,165,1,96,212,5,196,78,60,2,128,191,80,228,4,245,6,220,16,16,97,54,224,168,48,56,88,
148,4,0,74,2,205,97,80,23,234,137,10,128,232,136,237,80,24,203,59,149,5,72,236,64,66,0,128,176,8,11,134,
158,196,41,145,177,223,116,33,158,58,87,63,128,80,166,220,56,124,174,112,1,165,75,153,164,118,32,203,21,115,70,28,
216,29,191,114,193,205,35,147,10,46,70,105,114,118,37,21,55,91,224,178,105,189,175,164,172,124,34,55,120,172,172,121,
186,184,4,50,152,136,241,129,177,89,220,208,225,103,99,84,194,72,184,105,41,114,120,50,11,3,77,157,97,229,54,75,
149,70,43,105,118,71,25,59,203,24,242,188,123,86,47,72,221,79,193,61,178,51,10,93,99,239,71,95,230,120,223,82,
194,242,226,57,14,157,43,93,72,218,135,2,197,106,24,95,6,23,93,43,70,196,199,77,35,135,208,22,73,73,154,165,
42,113,218,206,165,47,71,217,218,186,222,5,147,51,21,64,60,12,88,92,238,191,161,138,232,179,95,133,164,119,105,58,
7,233,155,17,183,128,244,85,156,102,7,125,67,9,152,15,73,104,10,168,179,92,171,83,224,58,48,123,154,250,116,158,
81,31,193,134,63,11,200,184,21,49,50,11,249,53,184,93,93,22,99,225,160,122,26,63,113,183,186,58,185,215,29,27,
79,78,206,58,234,113,10,72,199,160,203,127,161,93,22,96,234,199,128,248,190,57,129,226,185,119,31,171,192,241,204,62,
167,15,196,168,229,48,212,210,84,176,178,72,158,56,181,205,60,63,106,134,207,53,173,71,52,176,223,117,110,107,113,214,
3,72,59,42,107,122,143,186,244,115,238,105,196,186,64,160,203,69,185,247,45,225,24,158,99,167,146,179,14,194,42,161,
170,150,166,72,25,43,225,50,187,170,136,181,173,46,141,220,92,54,23,89,36,96,217,246,234,47,254,28,121,149,225,163,
17,233,63,5,133,228,93,194,159,14,150,91,14,226,231,54,254,133,44,46,118,105,127,248,112,211,135,143,12,233,110,125,
32,217,194,28,12,92,249,11,166,250,108,169,46,118,96,255,0,225,211,146,41,225,124,184,159,73,184,243,163,140,23,61,
236,163,167,133,172,109,174,73,46,46,176,3,154,11,158,99,2,247,28,244,109,87,145,170,179,100,177,231,90,204,45,245,
173,24,109,76,120,181,20,66,178,128,180,22,214,17,213,29,13,115,184,52,248,214,32,217,11,114,217,151,220,219,209,6,
88,203,3,17,166,201,25,155,18,154,162,71,71,75,21,78,56,230,63,75,91,168,200,246,199,23,11,110,90,55,2,197,
66,30,223,33,251,152,58,16,196,242,5,38,63,152,250,47,158,150,90,137,11,131,78,57,86,73,166,224,217,172,237,36,
23,124,96,203,13,136,59,93,19,45,143,101,150,61,203,61,2,210,101,161,87,154,58,56,192,31,84,29,105,31,75,89,
91,60,32,57,246,96,26,223,175,85,139,111,183,18,109,178,164,176,204,222,229,79,115,134,99,109,110,80,195,48,44,39,
47,226,238,162,21,13,118,31,60,130,190,155,83,244,199,54,135,200,65,140,144,230,144,230,239,218,16,31,128,58,105,232,
47,56,244,37,155,189,233,204,180,189,125,5,67,157,224,24,189,59,79,131,214,52,118,19,241,94,63,10,51,184,229,113,
98,128,249,91,227,40,12,4,16,235,40,15,71,147,50,54,102,207,249,170,12,187,148,240,137,241,44,70,80,95,213,199,
96,216,216,62,52,146,60,248,177,176,115,115,136,1,1,250,235,36,244,71,255,0,236,235,157,240,172,71,26,201,21,121,
186,182,167,13,21,31,117,180,49,248,77,14,11,60,146,117,76,234,99,0,151,89,196,3,51,133,252,96,88,219,2,73,
178,163,245,199,71,112,98,213,84,204,198,177,60,227,138,86,195,36,142,108,84,172,154,87,179,80,54,241,156,254,39,200,
0,223,130,6,125,51,13,195,48,220,43,12,139,14,195,233,99,167,167,101,200,141,130,224,23,18,231,29,248,146,73,36,
241,36,170,67,129,93,146,232,49,154,234,234,156,111,171,172,125,65,140,66,222,172,52,83,178,55,181,236,101,129,180,150,
123,117,146,251,130,77,173,96,2,3,179,21,21,14,25,70,34,162,165,165,165,133,128,134,67,3,27,19,90,56,216,0,
0,8,13,50,232,228,48,73,53,8,109,76,177,3,32,144,49,207,140,233,23,105,115,120,145,114,46,54,64,36,115,107,
102,146,137,236,134,160,180,136,228,141,250,94,25,112,13,156,211,125,244,144,109,206,225,1,204,24,77,110,31,154,177,26,
250,236,106,74,156,62,73,98,159,15,160,138,49,3,104,28,216,180,74,92,246,17,214,234,62,63,141,125,60,184,4,23,
62,1,211,239,185,123,35,116,201,85,95,143,100,250,170,76,19,58,182,49,44,181,17,15,220,117,228,143,20,84,105,22,
107,205,182,149,187,252,160,238,64,127,56,51,150,77,204,185,11,56,85,229,108,221,131,212,225,88,173,43,173,45,52,226,
198,199,131,154,70,206,105,226,28,9,5,1,231,143,20,5,72,64,66,0,128,32,37,1,8,2,0,128,89,0,64,60,
168,1,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,10,0,128,155,
32,33,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,
0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,1,62,100,4,32,8,2,1,186,2,80,4,
5,130,3,35,27,114,16,27,81,83,72,226,6,131,232,64,116,160,195,139,190,53,155,229,54,80,182,185,232,169,114,133,
77,93,24,168,129,161,241,219,119,52,220,5,46,108,84,219,61,46,23,208,190,110,198,169,227,118,21,131,212,213,23,159,
20,199,25,112,83,72,205,80,147,60,230,123,232,247,51,100,35,12,57,139,4,173,195,223,81,168,198,234,152,28,198,188,
13,142,146,69,143,30,74,167,115,9,211,112,218,120,64,192,226,79,37,145,168,244,148,29,25,244,133,138,181,143,194,114,
30,103,174,107,216,36,97,166,194,170,36,14,105,23,14,4,51,112,70,224,160,61,13,15,64,93,54,213,184,54,30,137,
243,129,39,134,188,46,86,126,176,8,46,125,3,1,247,30,244,241,140,66,254,183,32,85,97,229,150,183,134,212,67,30,
171,139,237,227,149,10,143,71,95,238,23,233,190,60,6,158,90,44,15,14,168,173,124,174,235,33,247,206,22,8,216,0,
177,36,157,201,55,224,129,216,249,23,73,29,4,231,190,139,242,142,23,153,51,75,112,111,1,196,234,100,164,167,118,31,
137,71,89,119,198,46,235,152,238,208,5,136,227,196,16,169,15,151,56,89,1,140,160,8,82,227,101,10,102,137,133,242,
134,180,23,18,108,0,23,39,187,202,128,253,119,209,255,0,185,95,33,87,98,216,126,79,233,11,53,230,172,59,56,212,
81,178,182,170,147,10,162,137,244,180,37,251,182,158,73,92,28,68,205,105,97,125,192,104,47,13,189,213,49,62,187,69,
238,16,232,182,159,20,240,106,156,211,157,166,33,157,105,34,90,102,0,47,107,18,35,219,151,165,10,123,12,31,220,99,
208,139,241,41,195,89,154,67,33,211,161,242,98,187,56,240,32,142,172,105,32,242,191,62,75,29,20,108,85,92,79,163,
209,123,152,250,33,160,160,130,157,185,126,121,250,171,218,73,170,222,92,235,252,162,45,117,131,163,23,180,229,195,50,173,
5,104,219,169,26,221,34,229,126,139,58,52,232,127,18,197,230,201,24,85,68,80,6,197,4,51,2,231,73,44,142,17,
180,106,38,247,241,137,243,44,93,40,69,108,55,82,198,226,43,205,69,207,87,66,63,148,217,230,130,42,60,219,85,21,
56,96,167,47,46,137,204,22,5,132,236,109,203,110,43,26,114,224,102,204,117,53,125,40,112,159,182,250,2,247,61,228,
234,30,132,178,110,106,206,157,31,224,24,252,152,180,18,87,87,190,186,9,166,171,167,100,175,253,204,89,16,120,107,227,
12,30,48,210,92,53,130,46,1,183,34,199,80,228,217,250,150,135,160,110,133,48,246,150,209,244,79,147,99,189,137,190,
17,11,143,164,180,170,99,118,119,33,232,247,35,81,49,172,163,201,121,122,6,55,96,35,195,32,109,191,200,130,231,78,
28,23,6,165,131,68,24,101,20,45,96,217,177,211,70,0,242,0,212,37,217,165,132,224,53,212,249,187,19,199,42,113,
153,164,167,168,100,112,81,225,176,131,21,61,52,77,23,46,44,189,157,51,158,231,93,251,120,161,141,0,88,146,23,59,
50,7,217,198,57,31,115,194,228,216,20,7,15,18,142,33,132,212,82,213,202,249,33,112,37,237,123,203,181,92,238,14,
251,142,238,197,10,124,171,165,28,173,135,227,121,50,171,19,138,9,43,33,156,180,226,51,155,6,182,158,63,28,56,147,
187,24,52,239,163,144,28,247,80,35,127,42,98,85,248,231,185,223,14,196,50,198,43,61,52,178,196,77,45,86,63,41,
113,108,14,117,174,92,208,47,102,111,27,141,236,67,110,74,162,199,192,186,105,232,247,38,103,118,156,187,156,177,104,78,
104,195,224,234,168,115,99,36,107,170,92,198,139,134,213,55,111,9,136,115,35,199,102,228,92,108,99,50,139,105,221,31,
134,51,214,72,204,125,31,230,95,121,179,29,11,97,145,241,137,233,170,33,120,150,158,178,23,124,89,160,148,120,178,70,
225,193,195,200,108,65,10,88,216,234,220,229,229,252,50,187,48,102,74,12,15,12,132,205,93,95,81,29,37,60,109,23,
46,146,71,6,180,122,72,89,36,96,229,125,71,246,211,39,100,156,39,39,244,121,131,229,90,72,34,49,225,184,108,56,
107,101,99,67,92,230,177,160,31,24,120,214,46,5,220,120,155,170,107,51,97,242,98,216,125,115,232,51,12,240,75,79,
36,172,142,130,188,56,182,74,146,67,137,100,172,13,13,99,133,172,8,54,125,248,3,177,116,131,209,200,210,218,119,186,
29,6,80,211,160,72,108,221,92,175,221,116,7,145,206,184,12,121,163,36,98,152,54,39,140,98,24,125,53,100,29,84,
213,24,124,194,55,71,29,218,95,99,109,193,1,205,185,7,197,113,217,10,120,220,239,79,153,241,92,37,227,46,86,186,
142,22,53,174,167,133,150,96,129,172,97,32,70,0,177,115,182,23,118,205,219,107,40,13,58,56,232,233,48,168,107,159,
35,165,134,154,142,238,170,175,115,164,149,173,120,50,57,239,46,220,110,116,218,219,128,121,89,1,206,205,255,0,117,245,
25,29,176,224,66,138,146,26,89,97,153,173,198,106,29,21,52,148,160,130,247,57,241,120,194,205,248,173,237,181,201,224,
128,250,6,94,101,68,84,209,64,202,154,138,215,158,53,85,45,107,100,115,110,75,117,105,0,23,0,64,189,129,32,92,
238,129,157,204,31,42,224,180,57,183,18,204,108,194,199,191,85,17,50,150,92,74,102,234,144,196,219,185,176,177,228,92,
68,11,137,210,54,185,238,84,133,51,150,74,192,51,246,82,171,203,25,187,11,164,197,112,122,157,165,167,168,101,207,15,
21,204,112,55,99,218,119,15,27,142,74,3,249,57,238,147,232,134,143,160,254,152,221,149,176,252,117,152,181,5,85,51,
107,233,122,193,106,136,34,115,156,214,199,53,133,139,188,83,103,15,140,44,108,14,200,14,31,65,221,17,226,61,55,116,
175,14,79,195,177,40,48,200,219,78,250,218,186,217,99,116,189,76,12,45,14,45,96,248,206,37,192,0,72,23,60,85,
72,31,211,60,147,209,62,66,232,163,37,191,36,229,108,46,42,120,171,99,30,27,95,82,68,149,85,247,216,25,92,64,
239,179,69,152,47,176,185,220,15,95,44,14,138,147,5,195,232,48,49,140,210,138,232,35,46,146,165,180,130,150,63,27,
239,225,196,90,103,180,240,140,88,219,126,196,7,185,101,5,45,59,129,130,154,24,172,73,241,26,6,231,137,64,28,215,
90,205,8,14,116,18,215,67,45,116,184,131,233,27,0,151,247,55,85,168,22,196,26,63,124,46,219,86,173,71,197,216,
11,113,55,80,25,228,138,57,116,212,54,89,75,218,215,141,13,117,152,235,219,136,224,72,182,196,240,223,181,80,115,42,
97,197,36,140,201,4,198,11,216,53,178,248,214,223,115,226,216,141,175,109,206,252,84,7,27,8,192,227,203,217,139,50,
99,117,120,157,69,67,177,73,98,158,38,76,198,196,104,224,134,29,34,54,184,91,91,65,214,253,110,223,198,55,38,193,
80,117,241,10,137,42,48,210,105,226,37,161,165,193,154,62,61,199,2,79,109,253,6,251,168,14,60,244,113,12,13,209,
212,55,68,126,14,216,139,97,157,209,152,26,0,37,173,120,181,197,199,27,111,110,22,42,148,252,41,238,250,204,56,117,
70,112,201,89,62,136,64,95,134,97,79,172,149,225,183,145,162,105,45,27,11,141,206,157,12,212,27,125,181,161,15,198,
197,1,7,134,200,8,40,8,64,16,4,1,0,64,78,197,64,66,160,32,8,2,0,128,32,8,2,0,128,32,8,2,
0,128,32,8,2,0,128,32,8,2,0,128,89,0,64,16,4,1,0,64,16,4,1,0,64,46,128,121,208,4,1,0,
64,16,4,1,0,64,16,4,1,0,64,16,18,128,132,1,0,64,74,2,16,4,1,0,64,16,4,1,0,64,16,4,
1,0,64,16,4,1,0,64,79,153,1,8,2,0,128,32,37,0,64,16,18,128,176,227,186,128,250,63,66,121,22,28,
253,211,70,5,130,226,122,33,192,197,71,132,226,181,51,56,50,56,169,33,105,150,114,77,254,67,28,60,225,80,127,65,
114,95,69,29,3,231,76,142,234,188,191,208,174,86,195,241,231,199,36,148,212,120,208,123,161,144,181,196,3,173,174,47,
49,145,99,171,70,215,224,108,130,199,211,114,207,67,125,24,12,30,9,43,186,30,202,120,93,116,49,51,173,140,225,145,
57,130,66,219,191,67,141,245,52,27,128,123,44,118,189,144,92,245,249,115,34,96,24,37,53,84,81,224,248,57,100,149,
15,146,54,195,134,83,192,216,163,252,24,192,99,69,195,119,220,238,110,110,161,150,147,61,60,112,193,11,116,64,200,225,
101,172,27,27,3,109,232,84,151,103,243,151,221,83,154,126,18,43,101,195,103,171,115,164,164,173,169,168,195,75,159,118,
69,30,174,169,177,254,107,219,30,171,242,36,30,11,21,198,109,169,169,40,159,151,58,59,201,53,249,239,166,44,3,35,
82,198,239,8,197,49,8,233,30,47,109,12,46,188,142,63,154,192,242,124,139,35,73,253,104,193,48,76,96,227,117,56,
198,109,130,137,144,209,98,94,9,149,40,35,50,60,97,244,174,107,41,239,38,135,6,188,200,24,31,184,58,3,157,190,
229,3,62,133,129,98,108,204,217,107,194,170,176,234,250,66,233,102,166,154,150,190,46,170,70,58,57,29,27,129,13,36,
22,146,210,67,129,179,154,65,230,128,232,90,26,120,154,33,99,3,0,22,13,110,214,236,22,64,115,113,216,6,43,129,
190,146,122,247,97,148,178,139,77,51,94,25,32,105,226,208,78,205,184,212,9,220,129,195,125,192,31,133,189,217,89,167,
33,230,206,129,240,156,51,163,250,200,42,233,114,246,46,192,232,168,105,28,200,40,161,116,114,64,214,92,0,214,141,81,
141,35,139,129,184,217,10,126,16,113,220,130,132,49,241,64,77,182,217,67,35,43,5,205,148,41,250,71,220,241,209,59,
101,130,14,146,51,6,39,22,18,231,72,230,101,145,81,11,100,18,212,70,70,186,178,215,217,165,145,29,152,28,108,233,
109,196,49,202,152,182,126,182,192,115,62,11,89,211,86,16,204,62,142,151,23,154,177,239,167,196,49,10,43,60,64,100,
97,115,35,153,237,22,107,139,163,50,89,196,146,73,181,172,21,22,62,245,130,225,88,129,196,100,168,173,173,113,141,208,
189,173,131,78,168,117,151,93,178,59,87,140,226,6,192,94,195,126,103,97,14,228,56,59,221,135,225,172,174,173,51,84,
210,184,75,44,144,55,169,142,162,77,14,107,139,153,115,226,146,226,116,146,108,67,77,246,80,27,210,79,212,52,93,142,
113,38,205,13,226,74,160,252,179,238,193,205,120,72,201,56,102,95,169,197,204,120,148,82,156,64,225,212,205,18,53,230,
206,142,51,43,137,187,64,187,200,0,18,92,7,0,46,181,203,91,72,230,97,222,130,108,252,11,128,96,213,25,251,165,
92,27,44,66,206,186,92,83,17,134,130,32,73,22,107,222,3,141,199,1,167,81,88,104,249,198,229,95,248,77,51,251,
43,134,97,212,88,118,21,75,67,65,76,216,41,168,227,109,61,60,122,109,213,198,193,161,160,95,123,89,163,202,22,243,
173,52,76,180,25,47,45,49,144,210,98,245,148,173,168,107,4,112,54,90,217,154,102,155,119,27,146,242,198,185,247,60,
67,90,59,2,3,190,201,35,151,88,99,218,226,199,22,58,220,143,98,3,82,178,42,137,24,216,233,230,100,78,47,105,
37,194,250,152,8,46,2,199,137,27,95,146,3,87,20,172,196,232,112,153,102,194,112,200,241,42,198,150,6,82,190,164,
83,135,2,224,28,117,144,64,179,73,119,13,237,110,104,13,168,31,52,209,72,42,12,4,245,142,208,98,213,109,23,241,
111,126,118,227,201,1,165,87,135,120,69,43,160,26,88,210,45,170,253,199,218,161,79,21,93,134,75,83,131,28,11,223,
50,103,141,145,137,93,79,25,140,19,198,225,164,105,112,32,27,183,125,174,15,20,96,240,216,71,68,116,184,14,64,155,
46,225,248,189,125,45,61,67,165,143,75,170,13,83,94,247,56,150,72,53,15,16,54,205,179,27,96,3,84,177,77,28,
175,208,134,1,152,105,232,177,126,150,221,65,140,98,84,209,10,122,156,53,176,52,80,197,81,28,135,239,145,18,53,183,
91,52,135,48,146,36,28,70,193,84,75,159,159,253,223,121,167,1,48,100,188,145,131,97,145,209,245,98,124,90,102,186,
17,27,227,97,180,17,6,143,192,99,132,111,58,69,129,210,210,66,50,198,201,235,62,47,238,67,201,63,118,126,235,60,
173,19,163,18,82,97,147,63,24,168,189,246,109,56,212,222,29,178,24,199,165,16,149,150,195,250,227,72,199,65,3,124,
33,225,210,109,173,192,88,23,119,5,76,76,117,209,85,213,85,193,16,154,148,97,175,100,172,172,134,72,220,100,144,22,
128,208,199,7,0,219,27,222,224,223,107,89,1,243,172,26,183,224,204,140,171,155,179,212,184,245,29,85,75,164,194,106,
49,22,176,212,81,83,248,173,108,117,18,3,170,70,135,184,180,78,230,128,46,214,189,215,34,224,118,157,37,38,103,233,
22,163,9,150,152,57,153,97,244,213,66,87,57,224,10,185,99,144,134,233,4,53,218,33,115,93,103,94,198,64,109,193,
1,214,147,45,97,125,83,32,168,115,170,158,199,25,3,167,157,206,144,221,215,177,55,221,183,216,14,0,88,40,83,206,
81,211,99,184,29,77,64,199,223,79,137,205,85,136,201,29,5,69,6,30,98,100,116,242,2,99,134,112,11,188,102,217,
205,50,112,117,219,123,18,128,223,169,203,184,38,34,198,211,98,208,138,170,118,53,183,163,123,111,19,205,238,208,230,240,
54,34,225,188,184,160,59,56,45,24,161,130,86,16,231,204,207,18,73,28,11,24,227,196,105,7,136,0,129,126,229,72,
101,160,204,24,93,117,101,117,21,46,35,79,52,212,53,70,142,161,141,152,57,204,155,171,108,133,132,14,14,210,246,155,
113,177,186,128,233,7,153,90,88,14,157,127,132,230,220,113,181,188,170,131,248,241,238,150,206,177,244,137,238,158,205,152,
220,82,135,210,71,88,112,234,62,206,166,159,239,77,35,202,90,231,126,146,140,35,239,190,225,250,44,47,39,228,252,223,
159,107,235,48,186,42,188,66,120,112,108,49,248,181,107,40,226,156,70,58,217,195,30,237,220,110,232,238,26,9,216,118,
170,15,216,120,102,41,150,122,72,169,162,24,108,46,197,232,163,142,12,68,215,154,73,153,69,80,194,93,164,67,41,1,
178,185,175,104,37,135,107,88,157,194,133,185,239,9,109,51,26,214,176,56,54,206,107,90,205,68,27,219,97,251,121,42,
67,13,109,92,116,204,117,117,76,243,70,202,120,164,121,108,119,33,194,215,39,72,221,196,1,176,227,185,176,221,1,241,
220,237,238,184,232,127,163,172,65,184,110,101,170,198,125,242,112,214,104,41,232,117,207,28,100,2,215,200,205,67,170,212,
13,195,31,103,219,114,209,112,128,249,214,37,255,0,196,7,161,118,70,209,77,151,51,149,91,129,38,254,11,4,67,233,
148,160,60,62,37,255,0,196,19,43,140,54,174,147,7,232,247,28,175,150,81,40,136,226,85,240,192,198,135,130,3,28,
216,154,73,96,225,199,85,175,186,3,245,63,68,189,36,211,244,169,209,38,3,158,97,161,155,10,143,19,141,228,80,212,
56,57,204,124,111,44,126,147,193,204,37,183,14,218,226,200,15,69,77,135,210,225,181,38,42,102,198,13,69,76,181,47,
18,72,94,249,30,253,228,62,59,137,236,216,108,0,0,0,20,4,71,60,175,103,83,49,141,242,71,118,56,181,219,23,
142,35,203,195,201,123,42,83,198,244,145,134,227,152,182,80,146,44,23,50,209,96,239,146,122,120,140,245,65,173,109,57,
235,64,107,152,238,58,220,226,214,88,223,142,214,42,3,249,109,238,128,205,31,117,190,232,204,213,139,67,87,83,81,73,
21,115,168,41,31,81,55,92,243,12,31,122,97,47,231,112,203,243,227,196,170,67,230,119,186,2,16,4,4,32,28,144,
4,1,0,64,16,4,4,242,64,57,40,0,84,4,4,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,
2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,
128,32,8,2,1,230,64,16,4,1,0,64,16,4,4,160,33,0,64,16,14,72,2,1,100,1,0,64,16,4,1,0,
64,16,19,201,0,64,16,4,3,146,1,197,1,113,244,160,63,84,251,146,41,240,218,58,60,209,143,214,209,207,225,245,
2,28,18,130,166,120,195,169,0,144,245,179,199,107,220,200,89,27,120,141,58,77,137,187,130,128,253,29,137,87,226,184,
29,85,62,96,161,168,146,142,161,245,144,211,178,182,24,53,6,73,33,209,25,115,69,207,86,210,64,112,220,118,161,145,
250,11,42,212,138,175,1,131,19,124,76,198,225,129,230,80,195,169,133,206,183,90,99,119,54,151,13,86,28,54,229,101,
110,98,123,134,48,105,12,105,26,128,217,196,95,143,106,3,197,116,191,143,79,149,250,20,204,56,181,27,139,106,155,74,
96,138,64,210,116,62,79,16,59,110,205,68,249,130,143,97,148,62,146,63,148,121,179,56,187,27,206,245,149,46,234,153,
24,115,97,99,98,110,150,134,177,161,130,195,151,11,249,212,138,178,50,169,45,41,54,125,231,220,25,147,27,153,122,119,
204,221,34,84,82,181,208,96,116,190,11,74,237,32,6,212,78,75,110,59,196,76,126,255,0,219,89,26,207,232,5,22,
14,220,32,76,32,158,162,70,62,73,38,211,52,133,229,165,238,213,165,164,252,86,14,13,96,216,4,6,148,57,153,179,
116,142,204,175,14,28,233,250,138,31,14,170,173,138,170,35,224,111,115,180,199,20,177,106,214,12,141,15,115,93,109,39,
171,112,186,3,165,140,81,86,98,186,105,91,95,37,13,21,132,146,79,73,57,142,160,189,178,53,193,128,233,32,70,230,
135,7,30,54,54,29,168,15,206,57,251,27,165,233,7,165,58,233,226,123,113,92,3,3,166,129,152,78,152,103,142,23,
214,204,233,25,52,140,212,3,106,30,26,208,214,200,219,181,128,237,187,137,16,168,248,207,75,221,31,87,229,238,130,58,
72,141,185,99,222,186,71,208,81,86,182,104,106,155,36,115,117,53,204,12,180,109,217,164,54,73,1,35,146,32,207,195,
21,13,45,118,254,69,72,97,28,108,128,184,80,200,250,79,66,253,25,75,210,95,72,44,165,172,116,212,248,5,0,109,
86,45,87,8,241,217,21,236,34,140,157,186,217,15,136,222,205,220,118,105,84,151,63,114,67,149,97,151,52,192,201,50,
163,43,112,177,70,218,122,92,46,122,215,71,73,77,19,89,162,40,152,89,241,99,96,55,54,221,196,185,196,220,168,44,
125,211,2,201,88,102,93,203,56,126,7,131,49,148,144,209,182,45,82,68,253,38,89,69,238,247,19,187,220,226,108,53,
18,109,176,226,128,246,148,180,85,204,235,35,108,237,133,178,194,221,82,55,199,123,30,13,172,208,239,22,214,250,74,164,
59,77,36,19,226,145,183,106,2,218,3,185,144,121,32,63,149,190,234,28,221,67,137,123,160,243,84,152,76,84,177,81,
193,83,239,124,102,153,173,107,101,234,25,165,207,58,118,113,50,25,55,88,53,172,220,167,104,216,232,123,133,114,205,70,
101,247,82,71,152,30,30,41,178,229,4,213,174,112,23,14,150,65,212,198,211,243,222,127,69,100,145,173,202,231,245,13,
146,181,222,33,54,61,156,213,49,49,178,162,25,200,240,105,4,131,198,251,228,126,51,1,105,177,4,141,175,126,93,197,
1,225,243,174,119,197,242,77,101,6,49,83,129,226,120,158,91,168,112,166,170,126,25,135,73,61,70,28,251,184,154,153,
90,210,92,232,108,26,210,26,194,90,124,109,198,200,13,54,244,247,208,220,16,71,83,136,244,155,149,40,222,246,19,213,
212,98,81,199,32,26,136,221,142,58,155,184,59,16,15,104,186,3,133,138,123,168,125,206,212,241,131,87,210,174,3,32,
213,176,167,50,84,11,131,113,112,198,30,196,7,146,199,61,218,93,5,97,213,116,99,10,207,52,184,132,79,123,197,84,
141,162,171,15,137,162,55,22,150,52,196,3,201,126,144,65,34,194,231,185,1,234,58,54,233,239,43,116,153,128,224,184,
132,56,139,176,209,137,84,62,134,154,74,170,87,71,29,77,92,96,23,197,19,207,138,93,99,118,181,214,115,135,0,108,
108,7,208,107,232,178,158,25,134,213,86,215,84,24,29,73,27,34,146,178,71,61,242,179,83,245,176,7,113,113,47,117,
192,110,230,246,238,65,115,52,180,85,208,225,175,168,130,142,55,78,53,105,166,235,45,168,130,108,53,112,26,184,219,149,
236,120,40,91,159,143,51,39,72,153,209,185,162,187,14,197,162,50,62,42,209,35,232,181,186,154,86,72,237,154,215,105,
55,4,120,182,183,0,54,59,169,114,159,143,250,118,207,21,93,34,244,225,141,99,181,50,13,17,117,120,125,59,26,242,
246,182,56,24,35,216,157,205,220,28,237,249,184,170,77,167,232,127,112,136,171,192,113,12,199,143,225,89,71,19,204,24,
213,83,33,162,167,134,25,97,164,99,41,3,245,79,51,101,153,193,178,17,39,84,210,214,220,129,199,138,164,63,162,230,
167,84,15,123,217,27,31,31,199,1,218,203,77,174,65,183,59,114,64,114,232,104,177,153,90,93,138,226,212,210,184,147,
102,210,210,245,77,104,190,195,198,115,143,11,15,46,253,200,15,158,244,139,208,222,3,210,108,17,79,137,98,88,150,19,
214,192,112,234,234,138,6,182,26,186,202,18,226,227,70,233,30,9,138,39,72,117,56,52,93,246,0,236,133,103,225,254,
146,125,209,157,33,116,43,210,150,63,209,175,69,57,210,182,76,3,6,170,240,67,85,140,71,22,33,87,60,237,99,91,
43,159,52,141,212,64,112,208,209,192,53,141,1,8,124,246,175,221,125,238,132,173,169,116,238,233,59,16,133,207,1,164,
83,211,83,198,44,60,145,247,148,7,3,21,247,67,116,229,141,66,89,91,210,182,105,123,56,145,29,115,162,253,75,40,
15,221,185,62,167,58,224,249,63,34,213,227,121,143,17,175,198,61,230,130,108,94,121,102,146,87,189,242,94,70,198,246,
3,165,197,177,61,173,189,131,174,26,73,217,25,110,125,59,162,236,193,38,33,45,118,87,56,92,238,161,195,224,142,163,
195,43,113,89,107,231,115,230,145,228,71,33,148,106,190,150,235,4,18,0,176,8,15,171,71,45,52,50,23,54,40,195,
156,110,231,0,5,207,11,147,204,216,11,158,59,42,67,227,190,232,172,247,156,50,127,65,120,254,102,203,142,160,194,27,
71,74,249,14,35,88,122,231,135,151,54,56,225,100,34,215,116,165,251,63,87,136,5,236,78,200,25,252,129,15,146,90,
141,114,188,146,46,92,73,185,61,165,1,253,110,247,61,116,57,129,229,207,115,135,71,237,204,120,61,4,153,130,138,145,
245,237,171,146,158,55,205,76,250,151,245,197,141,123,129,45,32,24,193,45,223,197,226,128,250,252,152,153,195,221,32,118,
32,249,33,104,189,228,13,211,25,184,26,117,14,27,145,203,100,6,189,37,81,162,160,166,164,117,93,85,83,152,193,31,
95,86,240,249,101,35,155,156,0,4,249,135,4,6,158,101,172,196,40,240,143,126,29,137,211,225,88,110,28,241,136,87,
72,99,235,164,146,154,22,190,73,99,23,241,99,213,165,131,86,230,218,134,196,130,160,63,139,217,215,51,215,103,44,253,
140,230,204,69,206,53,120,173,108,213,178,220,222,198,71,151,1,228,0,129,230,84,28,33,43,192,181,246,64,110,80,82,
212,87,226,20,244,148,48,153,170,167,145,176,194,198,238,92,247,16,214,129,229,36,40,138,127,103,50,126,93,163,200,93,
29,101,252,163,66,116,67,134,80,67,135,180,185,223,190,190,54,221,246,237,58,203,201,3,181,8,109,201,77,5,70,109,
102,47,56,108,210,82,83,186,158,144,62,22,19,76,233,63,125,145,143,248,215,123,67,26,91,194,204,7,181,1,146,127,
12,116,46,52,145,62,73,200,118,145,35,195,89,118,246,187,123,94,246,29,252,118,84,167,207,250,104,204,89,123,43,244,
17,143,230,138,209,75,54,41,134,97,239,196,112,186,90,208,4,176,213,53,205,134,41,116,124,166,75,51,65,112,219,210,
16,140,254,68,205,180,166,238,46,230,73,230,80,20,186,0,128,114,64,16,16,128,32,8,2,0,128,32,37,10,16,132,
32,39,154,2,16,4,1,1,40,8,64,77,144,16,128,32,37,1,8,7,52,1,0,64,16,4,1,0,64,16,4,1,
0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,
72,64,66,0,128,32,8,9,64,66,0,128,32,38,200,12,244,144,182,162,178,56,100,113,107,92,119,32,92,141,150,186,
179,208,139,146,57,152,28,60,113,21,227,74,110,201,147,89,3,41,235,31,12,111,47,104,181,137,27,240,82,148,220,226,
164,204,177,248,120,225,235,202,148,29,210,53,236,182,156,43,11,40,6,234,144,132,1,1,40,7,36,1,0,64,16,4,
1,0,190,200,11,176,2,251,112,182,254,69,1,253,6,232,95,36,69,31,185,239,44,228,156,42,129,207,204,206,147,223,
140,80,206,211,28,116,210,85,233,124,58,158,108,28,77,52,76,179,24,75,141,248,13,208,167,221,33,200,24,229,102,51,
133,80,79,85,61,62,6,218,153,106,113,38,211,52,180,212,177,177,52,69,28,142,213,168,68,231,151,18,198,143,24,53,
186,142,196,16,62,162,250,76,191,130,140,26,149,142,138,158,166,89,13,45,19,205,57,145,196,150,106,123,26,109,226,93,
172,221,198,195,111,34,164,59,113,212,200,13,250,167,53,186,136,187,135,20,7,228,15,118,215,72,85,20,88,166,3,148,
232,235,223,4,52,116,147,99,85,209,50,227,174,115,129,134,6,29,248,95,172,117,143,246,74,133,71,243,206,162,93,45,
18,131,114,56,247,161,15,233,143,184,191,45,87,228,127,115,174,5,215,96,78,100,121,153,181,24,221,70,32,103,109,219,
33,123,99,130,19,25,26,188,104,89,172,56,109,177,7,141,213,7,233,97,49,150,176,57,178,73,38,166,8,250,155,129,
27,55,36,188,237,123,240,30,100,7,41,216,91,169,43,241,60,86,130,176,214,73,138,73,3,139,42,28,222,170,158,38,
48,48,136,203,27,168,143,140,251,18,110,231,27,16,54,64,97,196,177,70,96,216,118,41,91,141,98,90,40,122,189,49,
177,176,217,208,130,221,36,92,92,200,231,56,220,109,182,192,14,37,24,90,207,142,231,188,127,18,173,168,165,170,143,194,
42,252,10,55,54,153,166,19,24,155,67,11,220,209,107,141,110,13,229,189,244,236,165,203,99,143,156,112,247,103,159,115,
158,126,21,44,172,194,177,250,108,183,59,170,112,122,182,179,194,26,201,33,19,194,102,123,73,107,153,102,93,161,150,1,
193,192,238,44,169,15,229,189,65,115,219,172,142,59,250,80,26,200,14,198,90,203,184,198,108,205,120,118,92,192,40,37,
173,196,241,9,219,77,75,79,31,25,36,113,176,23,228,57,146,118,0,18,120,33,110,127,80,250,27,232,187,45,100,14,
133,48,204,51,3,141,248,147,204,78,170,196,43,95,25,141,149,149,36,150,201,48,107,218,15,86,221,37,140,36,124,64,
72,221,228,152,193,236,223,148,233,113,90,10,154,105,224,142,148,62,161,174,211,4,109,142,193,182,32,121,28,47,199,183,
133,144,167,179,164,170,194,113,90,234,168,161,125,59,234,176,249,60,26,104,161,144,61,244,114,22,7,6,188,143,136,253,
46,105,28,192,33,82,30,150,130,103,205,13,195,47,164,120,175,115,135,223,13,184,237,245,249,80,131,10,147,18,126,95,
165,151,29,130,146,159,19,116,45,117,84,84,115,58,88,153,37,183,12,115,128,46,104,60,9,2,253,136,15,39,210,206,
122,110,68,232,83,54,102,216,106,35,101,78,17,134,75,85,15,138,30,68,164,22,195,118,246,23,150,250,16,31,198,44,
95,23,169,172,174,180,178,58,87,13,222,243,197,207,38,238,62,114,74,133,185,251,235,220,99,208,176,196,58,7,195,243,
173,118,47,139,225,114,215,102,31,124,226,102,29,86,250,127,11,166,167,99,160,108,114,232,179,139,28,247,74,109,126,64,
243,84,140,253,137,12,116,116,52,144,82,97,209,181,145,196,4,113,199,27,190,35,70,219,92,220,128,128,205,77,36,52,
208,117,20,209,199,11,65,39,76,76,12,0,147,114,108,5,174,73,191,121,42,2,241,186,89,163,168,134,166,180,61,146,
188,245,110,137,189,91,161,97,104,22,213,115,114,14,163,171,110,35,109,149,7,241,135,166,172,209,69,155,58,116,204,184,
246,9,11,105,176,183,214,58,158,134,54,143,230,241,125,234,50,79,18,231,6,106,36,220,146,226,73,40,15,0,42,230,
2,193,199,210,165,138,153,102,202,28,117,58,230,200,86,245,31,217,46,128,250,59,139,163,207,115,78,79,202,245,49,198,
106,96,164,101,109,91,116,3,251,170,83,214,184,155,243,105,120,104,63,217,10,179,19,222,213,78,243,138,210,82,203,59,
227,33,198,88,152,210,111,38,145,191,14,13,23,231,107,236,128,154,186,199,134,181,240,211,25,165,141,195,75,92,237,32,
30,211,177,176,239,183,114,3,243,63,74,185,108,96,243,103,62,147,115,54,31,19,112,204,26,74,156,79,193,106,41,216,
216,241,55,117,122,105,35,113,7,83,218,38,116,100,234,54,221,194,219,32,108,254,99,203,44,239,171,146,105,94,31,35,
156,94,243,110,36,155,159,165,1,253,114,232,27,162,60,187,146,250,29,200,109,196,176,247,201,153,176,236,34,82,233,132,
143,100,145,58,180,182,105,216,64,54,2,250,91,115,242,77,184,165,129,237,179,151,190,56,22,33,131,98,56,54,39,29,
36,248,166,51,135,225,147,182,74,55,84,176,211,235,121,123,26,25,241,94,225,127,190,191,102,246,141,144,30,188,204,234,
89,154,201,106,90,227,43,220,99,14,210,195,107,95,72,31,133,97,207,143,50,128,225,231,204,193,135,96,93,24,227,217,
135,23,4,209,97,148,50,215,204,24,242,194,225,19,122,192,219,142,210,214,139,115,6,200,15,226,110,53,137,86,99,88,
237,102,51,136,206,249,171,43,167,125,84,242,56,220,186,71,184,185,196,249,201,82,229,177,205,177,186,164,61,239,67,57,
50,92,253,211,190,83,202,129,133,240,87,98,81,10,144,13,173,78,195,174,99,126,86,141,174,64,127,76,168,112,172,126,
60,207,86,246,230,31,126,98,173,171,124,213,26,168,217,0,133,174,144,217,177,200,207,141,166,45,12,13,32,223,77,245,
0,161,108,123,156,147,130,179,9,173,196,222,202,118,198,106,166,100,243,202,217,117,153,164,211,165,215,119,117,172,56,240,
119,114,11,158,130,128,79,133,80,225,120,118,37,80,234,250,137,111,3,234,105,104,140,81,153,0,115,203,158,214,221,176,
178,194,192,147,241,172,46,73,84,135,228,239,254,32,249,232,225,189,23,229,172,131,72,240,36,197,171,29,136,212,129,199,
169,167,241,88,8,236,50,60,159,43,2,3,241,55,67,153,46,78,145,186,116,203,25,73,177,23,199,93,136,71,225,86,
105,112,109,59,78,185,92,109,200,49,174,64,127,91,240,202,252,86,41,167,163,197,12,65,198,162,89,105,5,46,167,199,
21,41,146,208,198,92,90,208,28,26,55,110,253,198,202,20,238,10,218,86,248,210,70,209,24,117,133,200,187,135,109,185,
33,14,69,109,108,199,11,51,200,24,122,162,76,142,167,105,107,71,147,86,224,218,220,121,161,79,206,222,233,190,148,49,
12,7,220,209,154,176,241,44,240,84,226,18,193,129,177,143,105,26,155,56,50,185,250,143,198,61,84,78,27,108,53,112,
221,82,51,249,180,247,135,60,216,0,20,176,40,126,149,65,246,207,114,174,81,57,159,221,53,128,207,60,46,146,135,4,
15,199,106,173,201,180,246,115,47,220,101,49,55,206,128,254,141,97,172,203,249,86,146,44,74,90,112,39,115,35,162,240,
217,229,235,38,115,100,156,150,177,210,60,233,222,73,28,117,108,78,194,231,96,128,246,15,210,117,61,146,63,228,135,54,
226,222,80,123,15,111,145,66,156,220,71,25,102,19,69,43,234,177,40,218,97,132,190,73,36,102,150,217,163,114,0,216,
95,133,133,247,33,80,126,84,247,104,244,151,133,79,208,86,5,149,240,183,62,74,156,118,188,212,84,72,246,219,76,52,
205,105,210,59,1,146,70,249,116,30,196,35,63,3,19,114,128,132,1,1,60,144,4,4,32,8,2,2,80,16,128,148,
41,33,64,111,86,209,83,193,65,79,52,115,72,249,31,241,218,230,128,6,215,217,113,233,85,148,167,40,181,169,29,206,
63,47,161,67,15,74,173,57,183,41,109,86,86,90,175,168,209,176,92,131,166,177,10,144,32,33,1,62,84,4,32,37,
1,8,2,2,120,160,33,1,40,8,186,1,229,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,
0,228,128,32,8,2,0,128,32,8,2,0,128,32,8,9,228,128,32,8,7,145,1,8,2,2,121,32,33,1,59,32,
33,0,243,160,1,0,64,16,18,128,89,1,32,110,163,51,72,233,224,84,236,169,199,97,137,228,128,67,142,223,154,87,
19,25,55,10,78,75,155,222,122,13,205,97,97,137,204,33,78,123,26,151,185,147,143,211,50,155,28,146,38,19,164,53,
164,95,243,66,152,42,142,116,147,124,229,221,62,18,56,108,194,116,161,178,209,247,28,194,23,44,243,237,17,109,213,49,
177,22,84,150,8,64,128,132,1,1,54,217,0,66,142,104,64,128,121,208,15,42,3,218,244,75,146,126,16,186,103,203,
89,69,230,65,6,33,95,28,117,78,140,92,199,78,14,169,95,221,102,53,198,252,144,31,213,56,242,254,83,198,179,54,
29,154,42,112,108,61,216,134,92,175,157,184,124,77,113,104,163,147,64,140,18,208,64,218,32,199,11,139,1,98,20,22,
61,45,65,139,18,169,195,29,37,20,117,76,134,161,149,144,204,38,45,240,121,24,15,86,241,164,130,240,110,225,110,4,
27,16,110,133,61,85,53,77,64,99,131,221,44,108,105,177,116,142,190,174,211,228,228,169,13,137,104,105,170,107,122,242,
231,50,87,69,212,61,237,117,254,247,171,81,22,59,3,126,118,186,3,249,39,238,134,233,2,76,241,211,38,113,204,116,
243,31,3,171,174,52,148,160,60,184,26,104,15,85,25,23,225,112,194,253,182,187,145,131,230,57,43,47,98,57,227,164,
28,19,40,80,181,230,124,90,186,42,38,22,141,90,117,184,52,186,221,192,147,230,64,127,95,97,192,113,209,145,14,88,
193,232,240,204,33,212,148,238,162,195,229,170,171,240,152,227,16,176,50,153,238,100,97,174,33,218,90,92,208,230,144,46,
46,110,128,244,210,75,83,135,54,138,8,42,169,37,124,58,5,108,143,99,134,166,232,241,140,96,27,7,23,88,239,176,
23,226,108,161,79,46,252,241,71,134,230,153,112,193,65,94,216,240,242,221,90,217,213,9,1,102,160,33,213,251,232,13,
54,219,107,141,60,80,135,138,207,56,198,43,156,115,28,212,180,180,130,12,54,142,72,221,78,95,33,108,181,183,96,113,
146,195,226,71,103,104,111,50,237,119,176,176,81,153,35,218,101,60,14,119,58,42,252,92,211,194,200,172,40,97,141,175,
105,141,150,2,238,107,184,59,178,220,128,85,34,51,212,102,44,35,7,198,240,202,138,42,154,6,84,212,77,71,81,73,
12,194,61,78,105,150,39,49,205,14,27,139,131,109,246,84,135,241,47,16,140,64,31,78,230,150,190,35,213,185,167,136,
45,54,32,250,16,28,230,88,186,219,14,242,161,110,127,70,125,198,29,6,156,141,148,225,233,83,49,225,237,25,135,25,
166,46,195,25,43,110,112,250,55,13,164,177,225,36,160,223,185,150,249,69,82,31,169,170,171,155,61,21,76,117,178,201,
44,45,179,102,12,105,149,194,228,88,22,182,231,123,141,187,15,98,20,193,65,151,162,195,164,170,134,59,24,234,103,150,
165,237,154,119,72,67,156,251,134,130,127,4,111,97,123,55,96,54,64,116,240,236,62,134,44,94,124,76,67,15,92,248,
155,9,145,142,112,47,177,223,80,248,174,32,0,3,136,46,3,107,217,66,25,241,58,231,211,225,85,30,245,69,79,37,
80,31,122,134,105,76,49,185,251,108,94,208,75,71,120,5,1,157,181,194,89,136,137,193,227,112,1,109,135,30,40,15,
201,190,238,188,236,220,15,161,92,19,36,210,188,54,163,48,87,58,166,173,218,137,123,169,233,136,118,231,155,76,143,96,
177,228,221,149,7,243,163,14,164,172,198,179,5,54,27,135,196,36,170,173,168,101,52,13,38,215,123,220,26,221,252,164,
32,63,175,253,23,54,92,27,36,199,146,155,150,49,60,43,8,192,28,220,14,142,105,128,104,175,16,198,27,45,75,88,
60,102,177,242,117,154,92,243,227,94,225,1,239,41,166,196,221,152,102,124,131,15,167,193,225,166,17,196,11,111,81,36,
165,215,115,137,189,153,24,104,0,55,114,226,73,54,176,4,11,205,95,68,216,181,137,139,245,58,205,115,26,72,239,35,
187,189,1,242,223,116,22,114,57,35,220,241,153,243,64,170,150,154,122,122,71,193,72,198,75,160,77,61,67,77,60,96,
219,114,27,214,57,224,118,182,252,148,41,252,135,154,66,93,162,247,3,107,165,136,97,177,84,31,72,232,35,38,140,241,
211,246,92,192,106,76,113,208,137,205,109,108,178,236,200,224,129,166,105,11,143,101,153,111,56,64,126,242,170,233,151,164,
9,240,10,42,24,105,49,25,113,186,67,106,236,77,180,225,177,58,48,73,7,170,176,12,39,96,116,135,108,46,55,88,
220,202,199,216,122,36,198,36,198,50,179,243,52,206,51,51,16,55,142,87,151,235,176,217,193,250,143,29,64,219,186,221,
138,162,51,218,203,136,210,8,252,32,60,29,86,3,72,185,227,96,61,42,144,252,145,238,246,207,88,109,31,68,24,46,
83,142,152,69,139,99,149,90,164,46,55,112,162,167,118,190,70,192,58,98,203,126,107,187,16,31,143,125,207,57,4,116,
139,238,145,202,249,114,88,196,180,38,171,195,107,129,224,105,224,29,108,128,249,67,67,124,174,8,138,127,90,169,101,196,
159,92,204,66,111,4,164,142,90,114,38,161,138,49,43,221,54,160,90,254,191,107,128,207,23,70,158,119,190,200,98,108,
83,184,212,227,176,213,75,45,76,108,165,50,177,144,23,58,48,247,184,52,106,45,189,158,0,14,210,79,2,77,144,166,
92,87,69,104,166,117,53,84,80,79,13,67,36,21,30,14,201,157,164,56,117,145,180,187,226,235,109,216,94,55,0,237,
186,3,243,103,187,131,51,12,177,238,102,147,9,138,87,120,118,102,175,139,15,113,214,90,230,193,21,231,146,205,236,187,
88,45,253,173,212,7,243,24,181,250,136,179,143,153,80,88,69,33,224,199,95,200,160,63,94,123,135,250,61,197,170,115,
62,63,210,75,176,247,186,154,130,136,225,216,116,179,68,238,166,121,231,118,153,116,159,195,44,136,58,224,112,47,9,98,
220,253,231,76,215,235,254,3,29,36,17,248,141,14,117,222,109,205,161,187,53,167,136,23,38,220,108,128,222,161,175,213,
83,87,11,104,166,133,145,204,198,50,105,52,134,84,93,129,206,116,118,55,0,19,164,151,1,227,3,107,132,12,234,67,
43,36,115,116,199,120,156,235,27,126,22,246,219,181,8,127,39,253,214,57,207,27,206,62,233,252,195,22,45,85,135,203,
30,7,35,176,90,81,135,135,245,77,138,39,184,254,25,185,126,167,59,83,184,18,13,182,178,3,232,222,225,172,187,77,
22,113,204,25,242,181,179,53,148,208,199,129,208,188,70,75,77,69,78,167,190,228,15,22,209,66,225,115,176,47,29,161,
80,126,232,170,196,101,116,47,17,190,71,203,24,13,136,16,52,27,241,46,185,23,32,109,223,117,10,112,42,165,158,90,
166,98,62,19,60,90,96,240,126,160,237,17,115,159,126,177,195,155,236,3,64,189,128,191,106,3,196,230,252,94,178,89,
205,101,44,158,60,219,10,104,231,118,166,53,187,53,206,104,218,253,228,113,61,130,232,15,202,62,235,172,234,252,73,217,
51,41,58,166,105,223,5,11,241,154,183,74,221,46,235,170,136,17,181,194,251,105,134,40,237,127,151,222,169,15,203,214,
221,1,102,181,206,120,104,27,147,100,7,237,175,114,14,3,14,94,232,191,30,206,243,210,214,75,83,140,98,113,96,180,
194,150,78,165,237,134,22,245,178,63,95,38,117,174,136,19,253,158,5,66,159,162,163,206,45,164,165,109,62,61,81,130,
63,20,209,168,69,69,51,196,115,187,93,162,13,50,134,135,63,226,146,214,95,113,112,169,12,211,230,236,73,248,124,16,
83,73,174,171,121,27,214,106,234,164,222,222,59,91,199,176,30,92,84,185,81,243,90,238,144,223,85,155,177,140,43,29,
156,26,154,88,97,156,83,73,85,8,190,178,44,198,198,60,102,11,145,99,99,112,73,176,226,133,63,38,123,169,113,236,
15,21,233,214,163,12,203,53,241,213,97,24,61,44,84,144,186,25,27,36,66,87,94,105,250,183,55,227,55,172,145,194,
251,159,22,220,130,166,39,196,16,4,4,160,27,160,28,144,161,8,16,161,1,40,2,133,0,37,202,145,107,120,164,168,
101,109,71,168,204,152,84,20,56,5,36,241,61,206,115,158,214,157,95,153,117,212,96,49,50,171,90,81,107,247,115,232,
155,173,201,105,96,114,234,21,105,201,182,218,95,114,231,150,228,187,115,231,54,32,133,81,139,68,89,81,98,16,132,161,
66,16,32,28,208,16,128,32,8,2,2,80,16,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,
0,128,32,8,2,0,128,32,8,2,0,128,32,37,0,226,128,32,35,154,2,121,32,33,0,64,79,157,1,8,2,2,
80,161,8,66,0,128,158,104,5,138,20,149,10,89,161,67,56,163,185,128,209,117,177,190,181,149,83,193,44,111,234,218,
98,183,2,211,126,43,175,198,214,209,106,155,138,105,235,214,123,13,204,229,222,22,50,197,198,172,161,56,189,21,163,110,
20,239,180,190,96,160,234,161,142,185,245,115,207,44,143,234,220,101,183,0,221,184,44,112,85,180,155,166,162,146,90,245,
27,55,79,150,120,40,71,25,58,178,156,228,244,94,149,182,37,171,97,193,35,101,216,163,198,201,20,178,166,182,130,164,
176,84,4,32,176,65,97,101,46,91,17,101,72,77,148,185,108,18,226,194,200,75,16,169,0,226,128,253,121,238,41,203,
116,120,125,94,100,233,75,24,116,52,244,52,145,140,26,9,234,102,100,49,49,210,52,205,80,247,61,228,6,134,195,24,
111,248,182,64,126,238,53,52,21,53,49,203,5,13,68,152,117,94,31,225,142,175,17,52,64,27,96,26,199,18,67,139,
203,93,112,52,159,20,27,145,193,1,212,167,133,211,79,12,148,221,91,104,250,150,72,42,75,154,238,179,198,32,198,214,
11,22,157,33,167,93,236,47,96,13,144,166,122,220,66,159,12,162,158,162,75,71,77,4,114,84,79,48,220,70,214,183,
81,113,104,187,157,123,17,102,130,118,80,135,205,186,122,233,16,100,175,115,54,109,204,20,245,70,26,137,40,29,67,72,
71,23,84,84,129,28,122,121,220,7,57,255,0,162,123,21,12,254,75,98,53,93,108,112,211,13,152,193,183,144,108,16,
31,166,253,194,153,18,108,111,167,58,252,229,53,43,166,165,203,148,36,194,240,194,226,202,202,143,189,68,108,59,27,214,
184,158,86,5,1,253,14,101,45,91,96,163,152,85,198,3,99,213,49,14,213,19,77,183,210,227,103,29,249,149,10,113,
170,171,133,77,44,237,146,38,201,172,57,182,6,197,236,7,107,223,96,73,2,252,130,11,30,38,158,178,140,212,209,138,
185,29,214,86,86,182,154,155,173,115,230,211,53,67,220,99,143,172,104,62,46,166,184,7,31,20,1,107,238,16,167,107,
38,207,69,45,4,181,248,100,12,140,25,164,45,168,20,250,28,225,172,181,218,129,23,182,160,64,36,111,220,18,196,61,
221,63,88,251,62,71,181,165,198,227,127,138,59,207,51,223,230,64,100,21,65,149,144,117,147,1,33,119,90,216,203,134,
162,198,184,106,117,187,5,197,251,46,16,135,241,191,164,188,20,224,189,49,102,220,29,236,49,248,30,51,91,78,24,77,
200,13,157,224,111,207,107,32,62,161,238,86,232,61,189,38,244,132,236,193,152,40,196,185,79,3,145,142,169,142,96,116,
87,212,157,226,165,219,136,54,212,254,198,11,113,112,84,31,211,168,181,77,138,50,70,212,105,128,194,216,141,35,0,17,
177,224,223,91,79,146,205,13,224,5,144,166,114,3,30,239,29,205,109,203,110,13,129,191,61,185,242,186,128,214,196,234,
205,51,32,171,118,35,52,20,244,101,243,77,20,76,107,133,83,68,78,1,142,4,23,27,31,28,53,150,115,156,208,55,
4,132,6,54,226,144,212,96,140,173,142,170,70,211,207,0,156,207,160,130,24,89,170,250,72,184,218,219,90,227,133,174,
168,48,190,173,142,45,144,85,177,173,112,19,106,115,116,179,171,211,114,73,54,182,219,242,182,234,3,53,14,33,73,81,
134,195,81,69,63,90,195,24,49,134,240,120,63,20,135,115,4,16,71,109,251,208,31,206,47,118,126,124,167,206,62,232,
204,74,130,130,168,79,67,151,105,153,130,68,230,31,20,202,210,93,57,31,226,56,182,255,0,216,238,84,135,27,220,115,
144,223,156,61,211,216,117,84,208,137,104,114,252,18,99,51,106,0,141,108,179,33,27,243,235,94,195,250,55,228,128,254,
155,54,72,232,169,89,78,102,126,194,218,158,226,226,79,50,79,51,127,164,168,14,93,101,124,147,226,184,101,59,106,180,
83,207,215,76,240,214,188,61,239,140,52,199,166,70,157,45,23,47,187,28,14,177,195,226,148,41,187,81,140,195,67,28,
18,205,29,75,220,249,91,77,25,165,166,116,229,133,251,2,240,223,136,192,120,184,248,163,154,11,31,143,61,220,153,175,
19,169,203,57,115,37,8,106,131,235,43,230,175,146,24,193,145,178,67,8,234,161,144,0,46,53,61,243,157,184,128,59,
17,16,252,91,79,147,243,62,35,81,213,225,249,111,25,169,113,224,216,104,101,121,250,26,168,59,240,116,41,210,245,83,
67,169,186,48,206,50,52,238,28,220,26,162,222,157,10,3,244,31,185,171,43,226,221,23,98,217,142,175,53,229,12,104,
231,108,70,142,60,63,2,203,141,164,34,182,104,140,129,245,51,57,143,45,17,70,26,198,13,114,22,131,123,11,170,193,
250,255,0,20,193,49,1,149,205,108,209,177,181,206,104,113,134,54,186,77,36,241,111,55,30,55,58,121,135,89,99,98,
158,135,45,101,225,129,224,108,160,117,108,146,72,214,24,157,59,77,163,37,194,196,177,131,232,37,80,118,171,42,233,168,
233,99,234,153,168,135,105,112,105,1,172,176,177,121,239,59,119,161,15,230,103,187,55,59,253,215,123,168,113,92,54,26,
145,45,30,93,134,44,34,13,46,5,161,237,26,167,34,220,250,215,188,31,205,84,31,87,247,5,228,216,233,232,243,151,
72,181,240,176,211,185,177,224,84,242,200,60,81,170,211,79,114,118,211,165,177,3,229,64,126,218,110,33,133,214,82,186,
35,162,120,38,141,205,46,211,120,164,97,22,32,91,136,32,219,178,202,3,66,146,99,6,39,92,238,182,170,58,70,201,
20,84,112,201,11,25,20,108,100,45,4,195,167,198,115,92,227,185,117,141,219,96,0,23,52,166,87,99,81,69,88,232,
167,100,155,124,93,174,92,60,158,95,216,160,62,87,157,250,45,203,221,50,231,120,234,186,72,192,177,57,176,60,20,58,
151,11,129,152,147,161,19,200,237,47,158,98,198,11,150,146,89,27,78,161,113,19,182,220,42,67,98,139,220,179,238,117,
135,67,126,11,168,95,167,240,167,174,170,113,62,95,190,0,130,198,220,253,2,116,42,28,250,12,11,162,124,156,42,162,
54,150,170,162,153,211,54,155,107,143,189,151,222,87,158,77,36,14,100,142,4,15,89,150,114,238,25,150,232,227,134,9,
37,158,118,66,200,3,203,91,27,35,99,118,107,34,137,128,71,11,57,233,141,160,92,243,226,161,79,69,82,234,136,195,
99,108,109,145,238,112,102,166,186,236,29,254,91,237,96,128,227,71,141,83,62,141,147,67,63,89,77,33,187,30,203,90,
66,9,23,223,107,92,27,122,80,167,11,56,231,204,7,163,140,173,142,231,138,249,100,134,111,5,235,126,255,0,43,221,
27,165,130,23,248,59,3,119,12,214,235,52,216,13,78,34,251,148,49,103,242,30,187,16,171,196,177,138,138,252,66,115,
53,77,84,174,158,105,93,197,207,123,139,156,79,148,146,128,254,133,251,151,250,51,171,162,247,57,101,186,236,91,17,170,
163,162,174,174,151,29,118,27,75,247,167,84,23,57,145,196,249,165,185,37,134,40,141,163,104,23,215,168,158,74,148,251,
212,212,114,83,81,214,201,62,36,42,63,117,62,72,250,170,49,0,100,37,215,100,101,161,199,83,154,46,11,238,53,108,
108,16,135,42,190,6,87,101,92,69,209,203,82,47,168,67,40,145,195,65,115,72,210,222,172,135,110,78,192,29,91,241,
217,66,159,60,204,57,82,179,21,194,169,48,204,171,140,83,224,248,196,238,142,8,106,234,155,53,84,76,113,241,29,175,
198,212,64,105,117,137,185,219,116,7,243,219,165,60,205,87,155,122,92,199,177,170,188,88,226,165,245,61,68,85,166,153,
180,221,116,48,180,67,19,186,182,18,214,120,145,183,96,74,164,60,117,208,27,116,22,53,90,244,220,70,11,237,219,110,
74,22,231,244,75,163,254,142,31,147,176,220,38,143,18,171,172,120,165,203,180,180,114,225,146,104,109,35,42,36,253,213,
60,130,207,46,145,250,165,177,46,107,116,144,108,77,130,11,158,166,169,152,109,124,213,24,110,51,135,197,139,182,158,150,
122,131,134,23,176,75,39,136,11,64,235,8,108,111,212,26,3,201,22,181,248,170,15,53,95,136,65,134,207,87,95,45,
16,158,178,86,6,59,172,154,73,30,211,107,2,199,234,3,109,219,176,177,62,84,23,60,190,35,134,101,76,245,69,21,
22,106,133,178,80,225,14,150,182,169,226,77,18,69,20,49,23,200,76,141,177,54,99,94,192,47,96,231,240,4,40,15,
193,149,78,137,245,47,146,8,250,168,220,226,230,199,123,232,4,236,47,206,195,101,72,96,64,16,18,16,168,159,58,133,
28,85,1,64,16,4,184,8,9,80,169,18,2,25,36,116,48,154,24,241,28,98,10,57,94,246,50,75,221,204,181,246,
4,254,197,198,197,86,116,105,57,165,173,29,214,71,150,195,49,198,211,194,212,109,70,87,187,91,117,38,248,122,15,79,
137,97,78,170,194,165,21,24,165,100,173,130,55,74,198,63,73,23,107,118,229,216,186,154,24,149,10,139,70,9,93,219,
135,133,159,67,205,178,89,98,176,115,240,248,153,201,66,46,73,61,27,93,71,87,2,224,212,120,171,108,187,227,228,186,
58,138,21,77,76,133,110,65,110,72,8,84,129,64,10,164,30,68,1,1,8,2,0,128,32,37,1,28,16,4,3,130,
0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,2,80,16,128,148,4,119,32,38,232,0,8,
7,36,1,1,8,9,64,16,161,8,16,16,128,159,34,0,133,8,64,133,8,2,2,84,40,80,182,58,152,46,25,6,
37,83,44,117,21,14,133,172,96,112,45,104,55,55,183,53,197,197,226,37,70,41,197,94,231,160,220,254,79,71,50,171,
56,86,168,224,146,190,164,159,13,184,77,90,136,153,5,100,176,49,197,237,99,203,67,142,215,0,241,91,161,39,40,169,
62,19,174,196,209,141,10,211,165,23,117,22,213,248,236,207,75,150,154,31,131,212,144,55,19,183,245,87,85,152,59,85,
143,71,196,247,219,144,130,150,10,171,92,181,248,73,204,204,45,192,233,137,27,248,65,31,228,83,47,119,171,46,143,137,
158,236,41,184,229,244,155,229,191,194,121,80,199,61,237,107,65,46,38,192,1,185,43,184,189,181,179,231,10,18,155,81,
138,187,102,74,186,10,202,9,132,85,180,178,211,188,141,65,178,180,180,145,218,176,165,90,21,85,233,201,53,204,111,199,
101,184,172,12,213,60,93,41,66,79,93,164,172,236,107,89,109,56,54,28,208,197,162,16,4,22,8,2,11,4,1,0,
84,132,115,84,133,163,4,59,85,174,6,229,8,127,71,250,39,200,153,103,0,232,107,40,228,204,211,150,232,43,241,140,
37,145,102,64,106,224,212,99,172,169,251,237,218,56,63,68,125,75,8,58,154,75,119,224,128,250,174,99,206,85,131,13,
134,151,9,167,130,167,23,171,171,167,167,167,117,86,182,198,230,201,32,107,222,13,174,75,90,92,238,203,141,246,64,123,
202,83,49,195,5,29,44,53,50,182,34,34,99,234,15,142,246,183,197,18,56,243,189,175,126,119,228,160,49,77,45,68,
83,53,196,248,241,155,176,198,227,102,159,47,163,130,20,252,97,238,221,205,94,7,151,114,143,70,148,242,185,206,235,103,
198,234,99,123,137,116,108,212,232,169,216,226,73,39,249,103,2,121,89,82,31,137,159,121,106,136,30,64,128,254,141,251,
143,112,233,50,15,185,226,142,178,190,14,162,92,205,52,184,172,181,78,120,104,142,54,17,12,17,187,243,154,217,100,29,
197,70,15,175,73,158,93,142,154,74,156,14,178,146,76,61,239,127,91,41,133,238,124,172,177,13,49,157,128,58,237,187,
133,139,120,33,78,150,38,202,152,240,9,95,119,77,36,148,230,45,14,23,111,3,185,29,130,238,39,184,32,48,225,148,
18,81,225,113,86,117,173,128,8,118,100,114,109,167,79,27,14,3,129,13,222,219,30,40,14,43,241,195,91,134,224,181,
152,54,21,45,109,91,43,162,157,210,215,78,250,22,193,3,195,155,35,220,8,212,249,90,206,17,57,187,146,10,32,209,
237,96,197,4,180,241,218,71,62,48,109,227,52,216,155,242,237,182,219,42,12,149,53,21,53,116,114,105,108,141,131,78,
166,186,55,150,184,243,177,182,246,36,0,71,2,56,169,176,88,254,114,116,205,209,206,97,206,222,239,92,199,147,50,214,
31,255,0,16,198,49,38,84,198,206,12,137,146,194,201,95,43,200,248,172,104,46,115,143,119,106,182,33,251,203,163,156,
161,134,228,46,141,240,204,155,148,196,103,10,161,140,183,175,116,90,100,169,148,254,251,51,239,98,30,247,2,77,254,43,
67,64,224,20,41,232,169,159,41,175,115,141,67,204,70,48,12,96,0,198,1,114,94,57,146,120,30,203,11,32,55,38,
113,215,5,76,193,206,124,109,119,86,119,241,26,224,46,125,0,92,160,53,106,42,27,86,242,231,177,178,176,105,115,28,
237,218,199,14,14,23,28,184,234,28,10,3,28,184,228,147,213,225,242,69,79,40,109,76,242,50,176,200,240,211,0,100,
110,115,100,210,119,112,115,154,26,8,249,64,148,6,42,233,186,200,38,124,146,234,141,224,177,209,245,122,182,118,197,186,
79,29,175,199,141,247,64,121,252,47,57,55,4,192,171,243,78,108,167,102,19,135,97,70,170,103,50,26,129,43,12,80,
2,232,93,170,192,52,189,173,111,139,201,196,55,176,32,185,252,152,198,177,73,177,108,118,174,181,238,150,245,117,18,84,
187,173,126,183,146,247,151,120,206,230,119,220,243,42,144,253,203,238,27,201,120,157,39,71,179,231,104,115,5,70,16,43,
49,157,19,210,197,79,20,167,20,163,130,61,61,91,156,240,76,108,235,165,118,237,220,145,110,32,88,15,212,242,245,113,
84,85,75,87,88,102,146,166,80,94,29,41,123,34,179,108,35,137,150,241,24,0,189,173,169,206,36,146,73,8,14,85,
27,134,38,234,74,246,82,207,12,79,140,84,199,225,17,117,50,183,80,32,52,198,239,25,142,27,146,14,226,246,82,197,
185,167,142,199,140,86,224,245,94,245,77,77,135,215,197,19,133,53,69,68,94,18,34,127,34,246,7,14,176,127,100,108,
118,226,169,14,127,70,153,23,19,203,217,163,29,207,24,198,122,198,179,22,47,138,76,28,42,234,221,224,241,117,17,179,
75,24,41,153,226,48,53,198,77,33,188,47,195,138,3,232,46,205,51,197,135,19,83,138,76,35,185,119,92,95,167,78,
215,177,60,188,156,80,167,10,187,56,99,184,180,135,13,195,39,147,13,165,48,61,179,87,63,81,169,212,225,102,245,13,
119,139,25,28,117,188,30,86,111,53,1,159,46,224,248,46,25,131,197,67,132,225,108,164,130,156,25,68,207,46,146,71,
185,219,200,249,30,226,92,247,146,6,167,56,146,237,143,33,106,67,169,91,11,165,146,58,150,98,112,211,198,203,109,44,
122,152,227,168,27,222,224,131,109,133,187,110,161,77,79,124,169,234,41,33,158,146,165,211,83,203,49,211,36,78,45,14,
208,227,123,237,187,110,210,8,230,130,231,51,50,103,156,47,39,228,220,115,51,214,194,214,199,132,97,243,98,58,116,216,
56,198,60,65,217,119,72,88,219,119,160,123,15,227,254,39,136,79,141,99,149,120,190,33,49,146,174,174,103,212,212,72,
120,190,71,184,185,199,210,74,164,63,161,62,231,88,50,94,29,208,118,17,151,168,179,56,196,241,74,24,139,177,108,62,
154,164,24,97,168,170,34,160,30,172,27,72,224,193,28,70,79,24,2,194,205,141,208,31,90,25,134,139,12,197,13,24,
4,79,43,12,130,54,48,130,26,211,167,81,228,214,223,96,7,19,125,148,41,183,65,152,49,73,139,228,118,14,198,60,
106,113,133,211,29,227,189,134,167,1,185,191,198,13,216,109,98,119,40,11,225,21,46,168,199,93,138,205,24,14,143,239,
110,179,67,25,227,145,247,176,15,144,16,55,60,207,20,184,177,235,107,101,154,89,132,69,236,46,153,135,171,99,91,107,
155,124,81,222,111,183,106,3,138,43,171,33,169,146,152,206,216,229,100,46,137,173,99,132,151,144,113,118,173,198,220,45,
200,222,253,136,12,216,123,170,41,168,36,16,8,199,132,184,189,225,243,18,242,226,44,73,113,220,157,189,136,91,30,94,
92,106,76,51,23,172,195,231,150,154,39,65,121,34,101,51,28,216,225,135,131,53,234,59,200,44,226,237,62,47,11,89,
0,171,206,141,195,242,94,33,60,85,83,201,212,210,185,240,212,208,82,26,169,97,115,136,107,30,216,13,186,192,11,131,
173,229,190,193,8,109,226,24,227,223,134,214,140,66,120,40,233,169,110,249,235,12,162,8,226,141,135,119,190,77,131,27,
118,146,79,97,176,80,31,139,125,209,62,232,220,7,54,228,233,250,50,201,66,92,91,14,117,67,100,171,204,53,237,45,
125,70,137,53,182,56,25,177,208,13,175,35,198,167,216,108,56,154,67,243,118,88,203,181,249,167,57,225,153,107,12,137,
210,214,226,149,113,81,192,198,139,146,249,30,26,62,187,249,145,21,159,215,124,18,90,124,35,0,166,193,97,97,167,195,
40,233,161,164,160,141,164,25,76,112,198,35,107,94,15,63,16,30,226,72,55,64,104,230,49,75,83,128,81,201,85,73,
27,223,5,123,106,226,146,70,7,136,230,142,250,36,143,189,186,157,185,239,217,10,121,76,79,48,210,210,61,184,125,62,
35,25,169,44,50,182,156,135,57,240,180,144,211,48,0,219,87,43,110,119,186,4,121,158,144,241,140,87,32,116,23,142,
231,234,234,166,199,36,88,100,212,212,17,58,2,233,13,69,72,234,96,120,113,182,151,52,185,239,225,123,52,240,68,70,
127,52,164,32,128,57,129,100,8,194,169,15,170,123,159,50,91,51,207,186,7,42,224,53,81,181,244,50,215,182,170,183,
91,73,111,131,64,12,210,234,183,34,25,167,244,144,31,208,115,133,102,22,215,84,98,216,254,43,67,95,60,174,55,101,
21,59,226,140,19,33,113,121,116,142,47,214,110,6,157,154,209,200,241,81,20,243,149,81,67,132,227,85,16,208,81,62,
146,55,222,55,203,80,192,89,59,156,208,111,25,27,144,65,182,163,189,193,28,130,160,241,24,248,125,116,46,166,171,167,
127,82,230,117,114,195,165,204,187,121,58,227,112,70,220,59,16,88,249,183,73,88,220,120,87,185,179,26,171,195,113,35,
74,249,241,24,178,236,108,164,107,28,218,182,58,46,186,163,172,61,173,99,98,6,220,11,199,105,80,135,228,135,252,115,
110,10,130,16,18,55,28,16,168,149,10,16,14,72,80,160,37,5,128,66,164,45,186,11,23,142,55,203,43,99,141,133,
239,113,13,107,90,46,73,60,130,146,146,138,187,54,210,165,42,178,84,224,174,222,164,150,214,217,177,85,67,89,65,56,
134,182,154,90,121,8,213,162,86,233,54,237,90,169,214,133,85,165,77,221,115,28,220,102,91,138,192,84,240,88,186,110,
18,181,237,37,103,110,51,169,149,69,243,93,32,183,203,253,66,184,153,151,248,121,122,189,232,244,91,138,87,206,40,47,
234,252,44,245,245,76,30,245,86,146,44,5,52,150,249,165,116,148,223,241,33,210,189,231,211,241,180,215,137,226,27,244,
115,252,44,249,176,27,11,47,84,124,17,43,157,74,156,5,144,101,120,113,129,94,215,58,75,94,159,69,139,110,72,227,
126,238,197,195,167,140,114,174,232,104,236,225,61,22,47,115,112,161,148,211,205,21,116,220,173,230,91,90,187,107,109,249,
184,142,53,151,56,242,182,33,8,21,32,64,66,164,22,217,0,80,49,181,213,32,230,128,33,66,16,4,40,223,146,1,
205,8,66,0,128,32,37,1,8,2,0,128,32,8,2,0,128,32,8,7,36,1,0,64,16,4,1,1,36,32,7,130,
0,128,142,104,9,178,0,128,0,133,70,197,29,55,133,215,197,77,214,54,61,102,218,220,46,2,213,86,167,131,131,157,
175,99,155,128,194,120,222,34,20,52,180,116,158,215,192,91,16,163,240,28,70,74,81,51,38,12,181,164,96,32,58,226,
252,252,170,80,171,225,96,167,107,25,230,152,15,17,196,207,14,166,167,107,107,91,29,213,248,77,94,107,113,215,132,1,
0,228,128,155,108,128,89,75,150,194,219,160,176,75,150,193,65,98,80,182,36,55,100,42,71,164,202,84,49,214,75,88,
30,92,52,53,150,177,183,18,125,139,171,204,235,58,106,54,231,61,230,225,242,232,99,39,95,73,236,81,237,111,184,228,
226,144,182,12,118,178,6,240,100,206,104,191,149,115,48,242,210,165,25,62,20,121,188,222,130,161,143,175,70,59,20,154,
237,61,70,81,136,59,2,171,61,149,45,253,66,186,140,206,86,173,30,135,239,62,135,184,90,42,89,125,119,255,0,82,
63,133,153,179,124,90,114,237,33,183,26,151,126,162,195,43,149,235,75,163,226,114,183,119,67,71,44,160,255,0,234,63,
194,120,234,70,200,236,74,157,177,124,115,43,3,124,183,11,188,170,210,132,155,226,103,203,48,84,231,44,85,40,211,218,
229,27,116,221,29,124,211,21,107,113,40,95,93,35,164,145,209,147,191,47,27,146,225,101,210,166,224,213,53,171,244,61,
62,236,232,98,227,138,167,44,100,180,164,211,252,71,0,182,203,177,185,227,28,108,84,141,213,53,180,86,202,146,196,217,
5,128,8,44,44,130,196,17,98,132,106,194,200,44,16,197,162,60,138,220,141,31,65,232,71,37,51,63,116,235,151,50,
221,91,227,139,13,150,164,84,226,19,74,224,198,71,75,8,235,101,46,113,217,183,107,8,185,218,238,10,152,159,208,137,
122,74,195,96,206,20,56,148,204,163,132,214,76,34,108,82,198,36,115,186,205,218,202,115,123,130,219,2,116,237,165,186,
136,181,148,185,89,238,221,139,97,115,214,80,71,21,53,19,100,99,100,168,104,157,174,115,218,211,196,196,120,52,234,59,
147,203,130,3,105,217,146,146,0,199,85,202,218,39,54,41,100,38,165,226,48,216,216,205,82,18,77,128,1,190,49,191,
45,208,135,134,233,7,59,211,224,153,75,13,205,48,230,79,5,108,88,166,25,83,78,209,83,162,150,178,25,42,153,28,
173,147,107,62,46,170,87,60,238,3,116,180,170,25,252,245,233,115,21,194,113,30,154,51,52,184,13,101,85,94,15,79,
91,45,37,4,245,53,78,169,124,144,70,226,198,187,172,113,55,14,32,184,114,179,133,148,7,139,203,217,127,16,204,249,
187,12,203,184,53,51,170,113,28,78,170,58,58,104,90,224,211,36,146,56,53,162,231,97,185,226,118,8,138,209,251,143,
44,226,24,190,33,130,197,87,136,195,13,5,48,62,9,73,128,197,30,136,240,152,233,155,224,189,91,159,96,102,150,209,
110,243,183,140,116,139,18,129,30,199,10,147,17,141,207,49,185,238,128,233,14,137,142,12,37,223,131,165,164,220,155,94,
252,128,23,59,4,7,213,253,237,167,150,26,81,138,85,120,127,80,89,81,212,117,119,103,90,62,35,245,95,199,13,23,
176,248,164,248,219,216,32,55,103,174,101,53,21,69,109,85,100,17,83,128,52,186,71,6,6,220,128,1,61,238,112,23,
63,41,8,107,123,208,220,66,104,170,235,162,121,196,226,23,146,24,164,208,199,237,241,46,238,64,142,60,118,242,33,72,
139,18,116,56,149,86,19,24,116,144,209,77,213,84,185,164,190,58,122,135,68,201,68,110,229,119,71,35,77,199,101,184,
170,14,156,53,81,10,80,211,36,239,209,32,168,213,175,78,163,192,180,128,108,90,56,219,130,128,241,148,24,6,90,194,
186,81,204,185,211,10,166,116,120,150,37,13,45,11,167,116,38,62,174,158,24,154,52,68,78,238,107,222,53,61,226,215,
210,214,242,55,93,131,210,82,226,85,178,177,239,56,133,44,144,222,77,76,142,39,53,229,174,112,45,47,123,157,196,13,
64,237,103,92,29,149,66,199,60,230,10,186,124,215,29,13,60,177,154,119,80,75,59,190,243,33,144,72,217,88,221,158,
14,139,105,113,241,109,168,145,168,120,160,161,12,21,217,150,166,124,211,133,101,202,35,28,216,133,76,18,226,115,178,103,
31,189,80,194,116,23,155,27,131,36,207,142,38,18,45,180,174,222,202,3,179,54,41,162,137,225,134,90,185,26,210,91,
12,46,110,183,56,11,216,106,33,160,158,87,32,33,76,112,197,83,30,39,77,95,84,58,186,88,233,244,134,24,252,98,
247,16,93,227,3,181,133,154,90,61,60,16,28,186,138,185,97,164,6,178,179,92,177,128,37,158,158,29,17,200,235,255,
0,38,194,93,97,126,13,185,224,111,116,7,193,61,210,56,228,120,95,185,63,17,194,234,241,92,66,182,74,236,74,10,
40,25,36,193,134,105,75,204,242,79,40,96,26,180,178,48,192,193,226,13,64,128,118,40,136,207,193,112,199,45,69,67,
99,133,142,124,142,33,172,99,69,201,36,216,0,57,155,170,15,234,23,68,212,184,238,71,232,242,12,175,140,224,244,120,
16,193,91,5,29,29,39,94,217,42,171,35,234,90,249,166,126,135,22,179,247,68,147,29,236,121,17,112,161,78,157,102,
106,130,12,195,137,51,19,166,117,46,28,216,224,52,181,126,22,214,138,137,100,46,15,105,38,193,142,107,131,67,65,36,
184,27,223,123,32,34,124,231,67,12,210,190,60,66,23,201,213,129,23,90,194,116,219,153,111,48,14,228,115,40,91,28,
218,76,201,133,227,213,140,107,231,53,21,184,125,71,88,226,241,165,238,151,79,239,186,118,5,164,29,136,184,22,229,109,
215,37,143,109,151,170,176,156,191,27,105,112,172,37,239,168,175,121,168,174,146,138,2,224,249,141,201,146,103,222,205,113,
185,23,227,218,168,41,14,48,42,48,137,234,49,56,218,227,49,116,186,132,66,40,169,219,125,173,199,112,27,125,68,234,
46,223,110,8,44,108,82,81,212,205,142,200,250,217,93,11,36,241,169,95,51,219,251,176,245,65,207,112,109,195,158,25,
113,230,36,247,168,15,67,46,39,21,13,3,11,220,233,68,108,210,116,176,55,89,181,201,210,54,23,32,155,121,144,135,
150,196,107,234,49,108,54,106,202,47,7,150,122,73,95,17,161,172,149,244,177,235,17,135,53,162,66,194,11,93,169,151,
145,161,194,215,3,113,100,6,221,100,240,80,100,135,213,99,89,138,154,134,146,146,157,166,191,19,145,226,8,161,54,187,
143,88,255,0,136,15,0,55,113,22,230,85,7,226,15,116,39,186,94,131,57,101,124,71,163,188,143,4,213,88,37,68,
204,117,86,53,92,210,201,42,68,111,14,107,32,139,140,113,93,173,55,125,220,235,13,155,193,64,124,67,162,108,162,51,
215,76,184,14,93,152,1,79,61,80,154,173,197,164,134,211,68,12,179,19,111,236,49,222,149,65,251,39,1,195,242,189,
14,121,168,204,56,78,13,133,80,99,85,149,50,79,52,180,113,49,146,71,78,247,147,36,94,37,155,27,11,14,141,128,
32,3,242,148,45,140,122,114,206,79,198,49,230,229,188,27,49,205,151,42,95,5,84,117,84,174,150,166,26,29,103,171,
48,14,179,198,100,101,239,15,26,75,188,87,29,86,181,208,30,227,9,170,172,102,37,21,51,95,53,57,120,116,65,175,
168,58,163,22,32,216,131,195,98,59,56,110,130,231,83,6,154,74,73,132,81,59,145,127,140,72,12,112,6,228,19,126,
72,14,148,121,162,132,49,208,61,226,105,4,166,23,48,59,88,105,27,151,60,131,102,129,183,151,146,92,28,76,99,27,
164,193,169,157,14,22,202,120,220,194,249,105,169,48,253,17,9,101,36,185,193,141,27,106,115,174,73,183,105,59,168,14,
158,45,153,235,95,67,79,38,27,27,223,80,216,193,113,117,205,158,69,203,75,71,1,196,109,199,143,4,41,229,49,83,
139,226,184,108,245,78,115,91,60,128,177,163,173,29,108,100,180,223,84,95,27,78,192,19,192,219,130,3,229,248,159,75,
152,62,68,160,102,94,233,46,76,126,60,102,88,24,234,170,28,22,152,53,206,130,86,135,53,236,170,116,129,182,115,116,
184,150,182,247,212,222,213,72,124,43,166,175,116,14,106,233,110,189,244,1,163,5,202,209,73,170,151,4,165,119,136,72,
225,36,238,254,86,78,243,179,120,52,14,107,144,248,238,163,171,85,247,84,31,161,125,200,89,118,175,21,233,210,108,207,
79,66,202,151,229,156,62,92,66,8,228,112,107,29,84,226,33,128,18,120,89,210,23,143,204,83,97,79,219,181,152,174,
27,75,142,195,12,115,153,105,186,151,58,122,150,72,210,25,46,182,134,197,166,215,121,126,167,59,83,77,129,110,232,17,
183,142,230,10,41,40,6,15,74,233,94,232,102,142,153,179,53,189,100,101,206,220,128,239,193,241,200,104,60,9,230,16,
24,224,193,177,106,71,81,99,144,82,81,201,20,61,99,24,243,13,229,100,134,196,185,215,28,45,97,110,27,111,186,88,
54,126,103,247,105,102,172,106,131,37,229,172,159,87,136,154,131,139,213,201,142,212,68,249,9,149,141,141,130,8,139,135,
0,215,56,202,225,249,170,144,252,94,231,234,55,178,150,45,203,70,221,111,13,183,20,42,63,105,123,140,114,5,92,248,
118,104,207,180,245,52,180,50,211,245,88,21,21,85,92,61,116,76,116,141,235,103,37,154,154,93,118,182,22,88,16,108,
247,33,25,250,42,166,106,138,92,54,56,42,106,228,196,42,41,237,13,76,236,29,84,115,74,7,140,230,55,131,90,77,
237,126,3,107,146,155,1,228,42,48,136,113,92,62,190,102,62,90,255,0,10,108,166,119,69,170,64,1,26,73,219,226,
53,163,96,5,172,7,105,186,49,99,175,66,114,214,80,201,244,143,195,250,63,147,23,197,240,226,60,26,154,150,173,180,
145,48,56,239,170,73,28,75,244,130,92,75,174,77,237,181,145,3,242,103,186,243,25,152,103,140,11,43,245,184,76,48,
210,209,73,138,58,135,6,166,108,20,176,201,87,33,120,113,182,239,149,241,54,39,61,206,230,224,6,202,144,252,214,77,
205,208,17,222,128,178,134,104,40,44,16,88,155,33,149,137,178,21,32,5,208,88,144,54,224,165,204,146,36,4,185,116,
77,188,45,178,251,249,70,41,255,0,125,235,154,91,229,186,211,136,113,240,82,210,217,102,118,89,52,106,248,253,5,71,
233,105,43,116,220,234,230,161,92,49,56,36,196,36,50,72,248,182,39,176,56,174,30,91,224,252,27,84,213,149,254,7,
163,221,170,198,44,93,57,227,101,165,41,71,177,54,70,82,55,206,84,98,223,47,245,28,153,154,254,205,47,87,189,19,
112,206,249,230,29,127,87,224,103,184,172,135,254,5,94,235,110,41,100,253,85,208,82,151,241,96,185,215,188,250,238,63,
15,255,0,167,226,101,255,0,78,127,132,249,112,104,28,151,173,185,249,221,64,245,88,158,19,20,61,30,193,90,28,226,
254,170,39,88,157,133,207,251,174,163,15,137,114,198,74,159,59,62,143,156,100,148,232,238,106,150,45,61,122,48,125,108,
241,196,46,236,249,115,69,72,84,193,160,134,54,8,44,66,11,5,72,208,178,18,196,42,5,144,88,108,10,2,84,3,
107,33,77,234,204,48,209,209,211,212,26,136,228,19,11,233,104,55,110,215,223,210,184,244,177,30,18,82,141,182,29,190,
63,40,120,58,20,171,57,169,105,173,138,250,181,95,93,250,120,13,30,75,145,115,168,32,170,64,132,8,8,64,56,32,
8,2,0,128,32,8,2,0,128,32,8,2,2,124,202,0,168,8,8,64,16,19,205,0,64,57,160,8,80,16,18,161,
78,150,7,8,151,29,167,97,230,79,212,87,23,25,45,26,82,103,123,185,218,30,23,48,165,7,207,238,100,227,240,8,
49,217,152,46,54,105,244,180,41,130,158,149,36,205,155,166,195,42,25,133,72,46,111,114,57,139,151,115,207,52,54,84,
129,75,148,33,66,128,146,80,162,219,32,72,222,194,105,41,42,241,14,170,178,89,35,136,48,186,241,128,73,35,128,221,
113,241,53,39,78,26,84,213,223,57,220,100,152,44,54,47,19,224,241,82,113,133,155,213,182,252,27,76,21,48,199,21,
108,209,68,231,58,54,60,181,174,112,177,34,251,93,108,167,55,40,39,45,167,15,25,135,133,42,245,41,210,119,138,109,
38,246,219,156,199,164,172,238,113,244,11,90,202,92,205,70,199,165,203,180,114,123,220,250,184,107,234,169,157,36,134,55,
8,72,0,134,128,71,16,123,74,234,177,213,86,154,132,162,157,149,245,243,158,255,0,114,152,9,248,180,177,52,171,206,
155,148,156,94,141,181,168,217,173,169,241,179,87,49,97,173,162,170,130,127,9,154,121,42,131,228,145,210,218,247,6,220,
150,220,14,33,213,139,141,146,81,178,212,117,251,170,202,35,130,171,78,178,169,41,202,174,148,155,149,175,116,237,193,198,
122,12,149,17,118,95,173,255,0,180,183,245,23,93,155,74,213,161,208,253,231,180,222,242,139,150,91,136,255,0,184,191,
9,147,59,141,25,118,132,118,212,187,245,22,25,70,186,211,232,94,243,147,190,39,153,150,97,151,253,73,126,19,202,224,
240,204,252,98,158,162,42,89,231,100,18,178,73,4,44,46,33,160,174,227,21,56,170,114,139,146,87,77,43,159,54,200,
176,245,165,141,165,90,157,41,77,83,148,101,45,21,118,146,127,187,29,156,233,84,113,10,170,106,184,104,43,97,130,54,
24,220,249,225,44,26,139,174,23,7,41,167,224,163,40,74,73,183,175,83,191,1,234,247,193,198,60,194,173,44,77,42,
21,33,8,167,22,231,29,29,109,221,113,158,92,180,17,123,46,221,51,231,146,141,204,78,110,235,36,206,60,224,86,202,
154,220,72,178,18,192,4,42,68,219,116,184,209,32,132,13,16,71,98,168,197,162,167,210,169,133,128,227,197,8,126,128,
247,60,228,108,185,152,50,246,105,196,179,14,20,204,70,89,89,22,27,134,195,38,189,45,147,80,150,89,0,105,26,136,
107,88,221,55,63,190,110,21,102,27,79,208,88,165,46,31,128,208,225,211,87,97,143,240,166,212,7,69,3,72,46,137,
228,105,46,97,63,22,205,37,160,13,236,64,236,75,3,235,216,101,70,37,89,140,97,88,53,38,23,85,76,103,193,159,
81,239,163,219,174,24,100,18,134,150,62,223,17,218,75,75,79,7,29,185,32,55,241,56,104,48,92,29,184,56,116,117,
98,48,30,230,200,209,33,112,226,73,107,175,114,110,120,222,227,185,70,129,243,174,153,51,13,76,30,231,188,195,152,241,
185,106,25,67,77,11,100,167,166,212,215,10,202,153,29,213,211,178,80,69,157,24,113,47,45,2,199,171,29,138,160,207,
230,236,211,17,24,140,111,223,218,140,151,62,231,238,83,203,85,24,183,74,245,185,150,24,156,239,120,168,31,36,15,14,
210,89,87,61,225,128,142,246,234,123,255,0,64,158,73,176,187,89,250,222,108,191,89,85,94,234,65,32,50,202,192,230,
128,207,25,131,73,6,215,185,6,192,31,79,149,6,195,53,6,84,130,150,122,72,241,202,230,186,170,1,225,21,148,112,
18,230,62,23,27,49,143,237,14,32,30,55,36,30,68,148,177,79,115,65,152,5,77,51,216,254,182,50,11,154,247,27,
106,2,246,227,200,90,192,91,135,0,151,7,203,58,112,205,236,202,249,123,43,198,98,12,143,30,199,176,250,72,201,118,
242,67,13,84,117,19,155,114,109,219,11,119,227,169,200,136,207,174,212,226,24,86,11,87,137,22,87,207,94,232,102,156,
134,199,226,23,63,89,211,24,115,249,223,109,92,5,175,186,3,197,226,149,24,20,217,230,159,59,212,207,38,17,85,86,
200,112,215,66,252,65,253,76,247,96,100,77,115,69,153,36,250,245,6,200,64,216,233,228,10,160,239,209,226,240,136,43,
141,60,194,191,193,170,5,44,180,116,182,116,177,77,182,166,16,72,2,192,135,16,78,195,181,64,108,87,227,180,186,69,
61,76,173,5,196,69,20,141,104,123,201,223,240,92,64,119,1,103,27,1,113,116,7,155,195,43,171,253,232,139,223,104,
12,53,19,60,212,73,77,104,199,131,252,152,158,90,116,200,246,182,192,184,120,165,199,97,96,10,160,211,199,115,86,5,
129,101,106,220,203,140,84,201,135,210,225,177,10,170,135,157,170,24,208,235,53,145,158,29,100,142,179,27,99,248,71,144,
40,25,229,189,207,222,254,231,76,177,152,186,95,204,213,16,193,136,102,220,80,71,77,24,113,61,69,5,32,211,28,81,
246,68,36,117,143,202,234,129,227,116,33,245,233,160,154,33,95,49,169,134,72,28,246,152,58,170,125,4,51,72,184,121,
36,151,29,87,55,22,109,173,205,10,96,145,241,186,187,194,100,132,120,83,105,197,59,222,73,212,33,15,235,3,8,190,
195,81,213,219,207,128,80,167,47,18,196,232,225,134,170,89,222,32,16,176,189,242,185,183,208,27,185,54,28,71,119,31,
74,161,163,241,207,186,219,20,162,110,121,203,249,75,13,168,157,208,81,225,140,197,42,89,80,15,89,21,77,103,223,12,
103,86,237,107,98,17,105,97,248,186,136,81,187,35,19,192,251,159,176,42,44,83,221,3,129,84,226,20,242,84,209,225,
79,118,45,45,60,96,57,211,152,6,184,226,104,60,75,164,234,219,110,194,81,59,162,180,126,217,135,49,73,54,27,27,
234,176,201,41,167,55,124,172,115,192,1,228,146,231,92,124,107,155,155,158,41,98,156,236,74,118,85,213,57,210,152,167,
140,194,73,100,209,137,88,67,126,51,95,25,26,72,220,92,29,129,183,59,37,193,199,173,196,99,247,226,57,91,12,52,
113,73,19,156,120,189,145,74,7,137,20,113,180,18,67,182,13,28,143,19,178,16,156,153,81,57,206,212,244,7,13,158,
177,210,147,57,123,217,119,183,123,57,237,61,196,239,109,143,5,72,125,19,58,98,94,244,225,114,97,24,117,108,102,170,
121,156,36,235,241,168,41,98,167,241,124,119,120,207,105,115,141,246,23,176,60,84,7,55,43,230,204,143,133,80,67,46,
97,207,57,55,15,170,193,152,231,97,208,191,48,211,60,220,130,31,30,150,200,230,144,246,248,183,119,197,54,35,181,11,
115,110,94,156,250,45,171,171,163,196,241,30,144,242,93,3,169,169,223,36,66,106,175,9,168,138,89,133,164,109,226,99,
180,0,198,181,167,65,58,174,119,176,222,131,143,137,251,160,58,22,117,88,168,155,166,12,37,241,6,27,69,77,67,91,
35,131,251,109,213,129,111,167,130,128,240,39,221,73,209,214,88,193,49,106,153,49,202,156,219,136,248,100,210,208,210,97,
152,116,212,16,203,19,173,213,71,36,179,18,88,24,53,2,90,215,19,171,107,157,197,33,249,87,164,222,153,243,183,74,
88,163,95,152,49,30,171,13,129,229,244,120,61,37,227,164,165,191,54,178,254,51,187,100,121,115,143,111,36,7,207,186,
231,18,165,139,115,244,151,185,111,38,86,226,248,86,112,204,244,242,193,70,76,80,96,17,85,212,53,206,107,27,82,226,
250,162,192,210,11,158,32,137,205,0,144,62,250,169,15,210,18,96,121,126,138,133,244,152,68,13,101,28,236,105,158,91,
180,120,70,254,41,126,145,125,29,220,47,218,161,110,75,43,27,76,227,11,106,11,108,224,97,141,178,88,216,94,230,221,
156,190,132,7,42,191,26,174,164,169,142,106,56,30,99,117,67,76,209,134,142,174,86,219,131,79,16,64,224,65,238,60,
80,31,41,247,65,116,147,140,229,90,76,168,252,163,142,98,120,62,47,137,197,85,87,61,77,37,83,225,145,244,122,196,
80,53,204,27,88,190,57,157,126,59,118,89,8,207,125,238,123,204,209,230,238,128,168,106,171,196,245,56,230,23,136,79,
135,85,215,60,135,58,112,64,158,7,72,73,212,231,16,231,180,29,207,136,150,45,207,165,210,210,83,97,180,45,172,107,
99,120,170,159,172,168,133,193,133,239,45,184,108,131,240,154,209,242,69,129,55,186,20,229,226,143,146,179,19,109,94,20,
217,239,213,120,59,219,76,253,6,94,63,25,206,58,89,182,215,220,141,128,9,114,27,179,82,81,58,158,146,162,155,19,
53,116,221,91,73,117,48,37,146,18,47,213,144,225,171,196,34,214,27,30,212,69,62,5,238,182,192,105,241,172,151,128,
231,90,10,41,226,159,3,120,192,235,228,115,71,143,12,186,230,167,118,220,3,92,38,143,126,214,246,170,98,126,63,115,
137,42,88,92,144,210,120,11,170,44,126,212,247,48,225,88,102,95,232,73,248,134,39,79,78,250,172,205,136,58,168,54,
75,220,82,210,30,173,132,91,182,103,203,199,99,161,70,84,125,190,108,94,22,196,217,224,133,216,84,145,200,217,34,45,
5,225,194,196,22,187,99,177,6,247,27,3,222,136,24,165,162,155,19,195,76,81,80,62,161,155,52,6,59,247,206,176,
217,154,183,216,19,241,78,194,254,48,66,31,127,56,109,69,86,93,142,146,159,197,154,154,120,225,153,245,26,100,149,131,
72,108,142,63,130,231,157,141,207,16,9,226,168,63,150,222,235,108,197,81,143,251,169,115,21,39,134,10,170,92,19,171,
193,105,222,0,104,180,45,29,102,195,97,121,93,33,40,15,134,54,59,241,115,71,233,5,10,141,138,102,57,181,45,45,
26,131,119,241,119,250,144,183,177,251,235,163,92,187,87,144,250,48,201,24,78,41,29,67,106,223,135,201,139,86,209,117,
206,136,71,45,92,157,107,110,206,114,136,155,8,185,224,46,59,213,33,232,241,156,83,21,126,58,202,204,61,180,242,229,
158,160,194,233,42,30,122,200,177,23,59,239,108,107,26,119,140,198,28,90,93,177,33,192,110,20,7,74,131,92,217,126,
104,221,139,191,65,115,53,210,248,71,86,202,153,28,124,87,22,11,7,158,36,147,123,91,116,177,110,116,32,198,50,62,
23,91,135,51,51,102,58,106,108,46,170,99,77,37,69,68,50,50,48,251,141,49,93,194,239,47,105,36,16,45,226,155,
148,7,243,187,166,12,228,58,64,233,187,51,230,214,91,169,174,196,36,52,205,28,25,78,207,189,194,192,57,1,27,24,
0,84,196,240,200,9,28,84,101,69,172,161,152,176,66,216,148,45,130,21,34,192,108,163,50,81,212,88,5,12,212,69,
144,88,0,165,204,148,78,142,6,201,153,152,105,106,34,165,158,163,169,120,149,236,133,186,157,164,113,54,92,108,99,139,
163,40,185,37,125,90,206,239,115,148,234,195,50,163,90,157,41,84,208,106,77,69,93,217,109,59,57,174,74,140,73,240,
86,51,10,174,167,134,158,50,217,31,60,122,64,187,182,224,79,106,224,229,177,141,20,233,185,166,219,213,103,204,122,141,
218,213,173,153,74,158,42,24,106,144,133,56,218,78,81,178,215,45,91,27,232,233,48,228,232,131,179,157,24,31,219,253,
66,179,205,101,108,44,253,94,243,143,184,42,42,89,238,31,253,223,129,158,251,16,128,183,44,226,100,11,1,75,39,234,
175,57,66,119,175,79,165,31,104,204,240,237,101,88,182,189,28,253,199,203,112,250,102,86,98,180,244,114,72,230,54,87,
134,151,52,92,141,151,175,173,81,211,167,41,165,176,252,233,150,96,227,140,197,210,194,205,180,166,237,117,183,97,234,230,
195,42,106,176,147,135,73,139,85,190,153,145,248,177,150,178,192,52,92,14,23,228,186,120,226,33,10,158,21,65,105,95,
159,132,250,69,124,155,17,138,193,248,140,241,83,116,148,117,43,70,222,106,186,91,47,193,198,120,93,55,104,61,171,208,
92,248,254,135,154,153,82,219,43,115,92,162,87,74,183,48,209,58,85,20,56,116,121,114,158,178,42,185,159,88,247,0,
248,75,0,107,70,252,15,152,122,87,22,21,170,186,242,132,162,180,87,9,223,226,114,220,12,50,186,88,170,117,100,235,
73,235,141,181,37,175,99,245,46,179,153,101,202,185,208,56,144,66,166,45,11,33,141,136,64,21,185,44,18,224,32,29,
170,22,199,160,198,169,196,120,37,3,247,241,128,227,249,129,117,216,74,151,171,53,251,218,123,93,208,225,21,60,6,26,
107,134,223,133,28,18,23,98,120,198,138,170,96,66,16,42,2,16,132,4,160,35,146,0,128,32,8,7,114,0,128,32,
8,9,64,66,2,66,2,16,18,128,32,28,208,4,4,239,100,50,10,0,128,144,13,212,50,72,239,101,234,8,106,155,
81,80,249,39,142,72,75,52,58,39,233,34,247,191,46,229,215,227,171,74,26,49,73,89,223,105,236,183,43,150,82,197,
42,181,229,41,70,80,209,179,139,182,219,223,129,241,12,195,65,28,17,69,84,38,168,150,73,30,90,231,76,253,68,128,
5,185,38,6,179,155,112,178,73,113,19,117,25,108,48,241,134,33,78,82,148,155,77,201,223,98,86,224,71,1,118,7,
142,8,75,11,32,177,54,66,216,88,160,177,32,33,146,69,131,118,216,44,110,102,162,118,114,200,164,24,219,205,108,240,
195,31,82,239,26,87,6,139,220,46,14,96,231,224,151,131,77,187,240,30,175,113,241,195,44,124,158,46,106,49,208,122,
228,236,175,116,96,197,196,7,30,172,240,121,24,248,250,211,165,204,55,4,119,45,152,93,47,3,13,37,103,99,133,158,
198,139,204,107,248,9,39,29,39,102,181,175,81,164,214,61,242,8,227,97,115,220,108,214,141,201,43,144,218,74,236,234,
161,78,83,146,132,21,219,212,151,27,45,52,51,83,212,190,158,162,39,69,43,14,151,49,226,197,167,176,169,25,70,113,
82,139,186,102,85,232,85,195,213,149,26,209,113,148,93,154,123,83,61,158,86,139,86,91,105,255,0,168,144,125,13,93,
22,99,43,87,245,47,137,245,109,197,208,211,202,211,255,0,169,63,116,77,124,231,16,103,189,125,241,73,250,235,110,83,
43,248,78,149,238,56,91,224,209,80,241,63,233,159,226,59,25,2,61,121,127,16,22,254,114,223,212,92,28,234,86,173,
14,143,137,233,183,176,165,167,150,226,87,253,69,248,72,233,2,45,24,22,28,57,245,238,253,84,201,37,122,179,232,94,
241,190,133,29,12,191,10,191,157,254,19,157,145,67,143,190,96,124,152,190,178,185,121,199,249,126,179,162,222,221,73,248,
226,92,80,247,179,171,155,41,201,201,239,113,252,102,33,250,203,135,150,84,254,210,151,51,248,30,143,118,248,71,228,73,
55,233,33,255,0,35,193,136,28,247,8,227,99,158,247,27,6,180,92,147,228,230,189,14,154,74,236,248,218,195,74,109,
66,10,237,236,75,91,102,57,224,146,25,122,185,162,124,111,28,90,246,150,145,230,43,56,77,73,94,46,232,209,137,195,
206,140,180,42,197,197,241,52,211,234,102,185,104,178,217,115,134,226,87,73,28,85,185,134,133,137,13,75,133,18,75,84,
185,155,129,82,44,170,48,148,74,149,77,109,21,33,91,152,52,64,104,185,213,176,181,213,70,185,38,126,248,202,185,118,
78,143,58,17,201,216,30,43,79,212,71,69,76,107,177,10,216,11,99,125,45,69,97,108,142,18,56,145,99,27,122,150,
18,120,88,247,42,96,51,86,69,197,243,85,70,13,138,101,247,215,190,150,89,140,18,86,215,61,238,165,124,33,132,154,
130,235,130,225,170,218,28,223,140,238,225,117,2,71,213,160,204,56,142,5,209,212,120,53,68,166,174,181,176,67,78,42,
96,145,212,253,115,216,225,166,87,124,103,105,0,93,209,254,17,217,91,131,110,163,11,20,245,18,25,154,231,205,38,242,
58,96,68,146,147,205,215,244,237,203,97,178,22,231,230,143,118,14,107,142,131,35,229,28,129,70,75,37,172,146,76,193,
94,214,201,118,150,141,80,83,54,195,128,0,74,235,30,212,68,103,227,215,63,92,183,35,100,33,251,123,220,215,147,235,
240,174,129,232,107,34,166,2,76,199,136,73,136,186,64,52,57,144,65,247,136,139,220,77,180,106,235,221,191,3,107,113,
70,83,238,117,216,6,17,239,222,95,174,150,121,42,100,163,168,146,161,145,77,43,153,12,146,58,39,50,55,150,139,23,
104,118,237,7,98,93,191,36,184,177,173,89,85,12,88,193,169,146,74,147,215,17,8,131,91,221,27,72,4,151,150,52,
89,142,60,11,207,96,1,24,44,220,74,134,12,56,202,232,220,94,215,189,250,25,19,128,210,69,142,167,112,0,88,239,
198,195,180,168,83,241,167,186,131,59,98,120,135,74,56,46,0,234,137,139,178,205,27,11,153,43,195,204,117,51,59,194,
30,208,64,2,205,105,137,150,182,218,44,170,49,103,236,152,153,69,139,227,115,212,205,139,211,152,107,28,202,152,95,70,
253,77,107,101,107,94,215,72,29,241,73,212,79,101,184,42,83,66,162,166,154,162,142,74,42,79,123,157,81,1,100,129,
210,131,33,214,31,173,146,189,132,220,92,182,224,11,91,149,208,25,163,197,155,21,85,203,75,219,169,196,181,242,23,6,
92,222,215,55,54,185,225,198,214,82,197,43,85,136,97,213,149,51,18,232,27,57,128,198,249,11,108,68,101,214,13,213,
200,220,18,27,123,128,9,60,144,135,37,213,207,171,196,225,192,105,196,213,117,243,176,186,10,118,176,135,74,3,131,90,
219,186,218,157,184,112,3,109,7,81,32,32,71,229,63,116,55,74,149,217,203,48,82,116,125,132,214,211,86,97,24,44,
134,55,62,133,167,171,175,174,221,174,123,77,238,246,50,253,92,103,159,140,239,195,84,155,79,213,25,78,131,24,200,56,
30,27,146,170,169,233,233,78,9,65,79,71,120,221,169,197,218,58,201,12,157,132,202,249,29,228,178,133,61,28,24,140,
148,229,147,56,189,238,133,238,211,44,196,189,247,59,159,24,239,99,216,118,236,228,151,5,232,107,240,204,187,151,233,227,
129,212,241,186,105,37,145,177,16,231,189,142,115,139,221,166,231,125,201,59,236,54,177,228,168,102,156,24,164,149,120,238,
31,21,5,59,95,53,76,228,77,36,207,217,141,6,250,131,173,96,3,117,60,184,142,86,80,31,207,30,149,115,132,249,
239,166,140,207,156,100,125,198,41,136,205,81,30,247,211,30,162,35,30,64,192,208,169,17,247,95,115,158,84,165,111,67,
185,151,28,196,157,81,1,199,234,162,195,41,42,41,36,234,170,160,142,153,194,105,36,133,246,58,28,101,116,44,14,177,
224,225,100,7,222,7,128,150,152,217,45,93,52,66,54,128,216,234,159,168,56,15,223,26,243,227,106,190,253,151,223,185,
64,91,50,102,218,134,101,252,39,35,72,218,182,83,208,193,17,123,158,70,186,161,164,185,178,204,241,241,228,121,37,196,
108,54,185,8,83,199,23,199,138,84,245,13,158,173,206,150,70,196,42,152,211,166,43,155,52,190,71,89,177,128,121,147,
110,212,184,71,200,253,211,70,108,11,3,203,120,13,78,41,46,33,136,215,25,113,106,141,101,129,180,145,181,198,157,144,
196,89,179,163,115,153,44,154,182,190,166,219,130,34,61,167,230,192,251,31,138,223,66,160,184,154,194,193,160,121,2,2,
189,97,191,19,233,64,72,149,192,115,244,160,32,200,231,40,91,148,84,133,163,32,60,18,46,2,3,247,151,68,109,151,
39,116,17,149,242,195,112,167,201,81,87,76,236,193,80,246,139,137,100,171,119,222,226,210,223,26,237,134,56,143,111,223,
54,81,176,118,35,204,50,191,23,247,182,76,45,145,76,88,249,11,163,241,35,133,141,32,120,215,59,56,184,134,181,188,
120,147,97,186,20,205,85,88,100,165,101,43,91,36,236,154,109,93,108,173,105,107,31,167,75,99,136,218,236,97,3,118,
146,67,157,115,116,23,56,110,101,84,53,230,42,88,225,158,179,172,142,38,208,61,230,31,29,228,53,158,55,6,220,184,
110,125,8,15,202,93,55,230,10,188,107,166,220,101,149,56,157,54,32,204,45,237,194,41,230,165,133,208,197,213,83,142,
172,104,107,137,32,92,56,222,251,146,79,53,65,237,189,204,152,229,91,113,188,201,148,225,174,150,39,87,225,199,19,166,
133,178,6,182,90,138,59,201,164,223,153,133,211,219,188,4,33,247,250,124,83,19,173,136,26,80,90,58,176,246,212,212,
188,129,45,197,236,26,209,168,139,30,36,128,161,108,116,232,113,73,1,158,141,216,132,83,85,54,242,54,48,198,198,230,
83,184,216,93,141,55,112,6,237,215,206,251,161,110,116,48,186,166,81,84,75,95,94,48,234,166,150,58,150,40,108,227,
20,109,120,241,159,113,98,36,248,182,35,135,118,232,65,143,71,71,159,50,61,127,71,81,97,20,52,148,184,157,27,232,
95,40,148,49,176,206,75,93,4,239,213,114,231,245,204,139,114,120,60,219,152,84,135,243,158,178,158,90,74,217,105,170,
96,124,51,194,243,20,145,184,88,177,192,216,130,59,65,4,40,17,52,195,92,161,145,141,79,59,53,189,167,151,210,166,
187,153,112,31,189,134,41,22,93,195,233,114,78,15,134,225,236,164,203,88,117,46,23,5,123,39,21,62,248,201,167,84,
239,179,108,25,105,100,149,182,220,147,185,84,196,223,160,143,16,167,130,12,69,245,20,216,93,16,104,52,206,168,38,71,
87,56,222,241,70,193,241,131,71,198,113,179,91,192,146,108,16,167,209,122,56,196,233,49,108,233,60,143,193,176,200,229,
167,130,157,147,62,63,20,206,232,201,234,28,226,77,228,107,5,244,139,108,119,60,144,88,250,14,107,198,171,233,197,69,
37,12,115,71,52,205,212,234,168,158,0,105,183,14,219,142,103,144,64,126,91,171,131,10,162,206,216,160,199,50,6,67,
197,113,74,199,156,66,26,185,112,102,205,52,145,151,22,202,250,135,184,150,153,186,222,77,30,48,118,163,100,185,14,182,
95,197,37,160,197,155,139,212,228,172,138,27,27,157,20,84,163,46,210,68,103,228,116,18,208,72,102,218,136,59,92,95,
138,92,182,71,122,167,164,134,55,19,129,212,152,151,131,207,78,72,154,12,50,56,160,141,164,155,233,45,141,129,174,45,
225,196,141,247,186,92,104,158,75,24,197,170,241,236,122,124,74,90,217,186,201,246,145,133,238,34,67,199,91,139,183,116,
155,88,240,0,94,193,1,76,79,21,175,192,178,177,100,184,253,6,29,62,41,74,217,222,247,31,8,138,24,26,75,196,
149,12,140,56,176,57,205,13,99,72,214,73,216,1,114,129,154,180,25,215,1,199,40,48,236,81,147,207,174,72,217,35,
53,16,27,19,205,174,198,142,45,33,219,31,47,4,6,206,63,210,115,178,239,68,217,239,28,195,226,214,216,240,159,123,
225,125,67,52,200,202,186,167,117,49,189,159,37,236,97,153,192,142,33,183,218,234,134,126,14,121,5,254,40,176,178,16,
168,66,162,192,119,44,76,210,37,12,201,178,151,45,139,89,67,37,17,100,185,116,76,141,111,139,216,177,185,186,48,212,
52,216,108,82,229,113,44,216,203,136,107,90,73,59,0,5,201,81,187,25,66,155,147,73,43,182,100,158,150,166,146,81,
29,85,52,176,184,141,65,178,48,180,145,219,186,194,21,33,81,94,13,62,131,145,137,193,87,194,77,67,17,77,193,189,
118,146,107,87,30,179,209,228,125,241,202,145,255,0,74,239,215,106,235,51,125,84,163,211,240,103,186,222,235,206,204,43,
47,250,111,241,68,244,121,138,31,254,76,196,157,204,49,159,249,141,93,94,2,127,218,169,174,159,115,61,206,234,240,255,
0,250,30,46,92,209,252,113,60,206,73,219,60,80,131,253,191,212,43,182,205,255,0,194,207,213,239,60,6,247,154,179,
252,58,254,175,194,207,163,227,44,13,202,88,157,184,248,51,247,243,47,45,132,119,196,83,233,71,221,179,250,122,57,54,
46,222,142,94,227,229,24,3,117,102,172,60,118,204,62,162,189,150,53,219,15,62,131,243,118,230,41,233,102,248,85,252,
203,220,207,127,29,51,131,36,54,225,19,255,0,80,175,55,42,154,215,74,247,159,106,165,133,106,51,127,203,47,194,207,
150,134,218,32,79,101,215,174,190,179,243,186,135,152,155,226,47,87,69,83,71,43,99,171,133,208,189,205,15,13,127,18,
15,2,177,167,86,21,21,224,238,109,199,101,245,240,114,80,196,65,197,180,154,79,137,236,126,179,89,205,54,184,11,106,
103,2,80,118,185,232,235,163,195,6,66,163,124,51,211,186,170,236,214,214,200,11,133,245,94,225,117,148,93,95,28,154,
146,122,58,254,7,186,204,169,101,235,115,180,37,74,113,117,124,219,165,37,125,122,87,186,218,121,205,55,93,157,207,9,
162,87,77,150,87,48,113,34,198,201,114,88,173,149,48,104,4,32,242,33,5,144,182,54,176,202,120,170,177,138,106,105,
195,186,185,36,13,118,147,99,111,42,211,136,155,133,57,74,59,82,59,28,163,11,79,21,141,165,66,175,209,148,146,118,
213,168,244,149,152,85,25,194,170,29,174,168,152,34,115,227,14,152,184,2,59,172,186,186,88,153,248,72,171,45,111,136,
247,120,252,151,10,240,149,101,121,249,145,109,94,119,73,174,102,143,38,66,238,79,155,180,84,236,21,48,104,121,66,24,
216,133,72,69,149,32,182,200,2,2,16,132,160,33,0,64,16,4,1,0,64,74,0,128,32,35,146,2,80,11,108,133,
37,0,80,161,11,98,84,41,191,131,65,77,81,141,65,21,100,110,124,38,229,205,107,180,147,96,121,174,62,42,115,133,
39,40,109,59,156,131,15,135,196,99,233,210,197,69,184,59,221,39,103,169,62,30,147,46,55,5,21,62,48,232,232,34,
124,112,232,105,210,247,106,32,219,125,214,24,57,212,157,59,212,119,103,35,116,120,108,38,27,26,233,224,226,227,11,39,
102,239,175,135,95,17,213,202,109,38,155,16,54,224,98,255,0,82,225,230,111,206,135,175,224,122,61,196,65,202,150,43,
253,159,242,39,53,48,140,50,148,255,0,205,119,234,132,203,159,159,46,132,101,187,74,110,56,90,47,249,165,238,71,150,
182,220,23,110,124,237,33,96,128,89,5,137,182,202,22,218,133,138,92,182,44,209,186,141,153,198,58,204,161,171,6,206,
68,96,123,108,165,12,14,192,42,29,44,17,60,138,155,93,204,4,219,64,230,66,232,115,57,201,86,138,79,131,226,125,
107,112,212,41,75,46,171,42,144,77,248,78,20,155,250,43,141,26,121,210,24,98,118,26,97,134,40,245,199,37,244,48,
54,246,112,227,101,191,41,148,165,225,52,157,245,175,113,213,239,129,66,149,55,132,116,160,163,120,206,246,73,94,210,91,
108,145,198,193,112,220,71,16,197,90,234,10,126,183,168,33,239,37,193,161,162,253,235,157,139,196,82,165,77,248,71,107,
234,60,182,231,242,140,118,97,140,139,193,211,210,208,106,79,90,86,87,231,50,102,26,122,136,179,69,97,170,143,171,145,
239,235,52,151,3,177,27,110,22,24,25,198,84,35,160,238,150,163,126,234,112,181,233,102,213,222,34,58,50,147,210,181,
211,212,210,182,205,71,169,202,76,46,202,218,64,223,194,159,250,173,93,70,102,237,136,245,47,137,244,61,195,195,75,40,
178,244,147,247,68,212,207,145,185,146,225,77,236,134,75,252,240,183,228,210,77,84,124,235,220,117,187,229,210,148,39,130,
143,242,79,241,35,183,209,195,1,203,245,228,243,169,31,168,23,3,62,127,198,135,71,196,245,155,211,83,94,78,196,255,
0,220,95,133,19,210,36,87,193,168,15,100,238,253,66,166,69,47,226,207,163,226,108,223,90,141,240,56,103,252,239,240,
179,159,209,244,55,126,41,113,196,71,251,87,39,59,158,170,126,179,162,222,191,15,121,99,47,197,15,137,214,206,172,234,
242,89,219,249,204,127,181,112,178,151,124,87,169,158,155,124,24,120,60,138,223,245,33,241,60,102,94,112,25,179,14,61,
147,131,244,21,222,227,151,246,121,244,31,42,220,188,146,206,48,175,249,215,196,203,157,156,102,205,207,113,36,253,230,62,
62,117,134,80,180,112,203,165,156,157,240,230,235,103,50,127,203,31,137,231,92,203,5,218,38,120,89,66,199,70,146,146,
130,92,191,87,60,204,168,240,182,126,244,230,184,8,199,14,34,219,157,207,53,197,171,82,164,107,70,49,107,69,237,227,
59,220,14,11,7,87,45,175,90,170,151,133,143,209,105,249,188,27,117,93,189,124,103,63,171,1,203,147,115,165,116,210,
96,180,90,233,115,23,4,99,115,110,178,76,213,40,220,198,230,236,178,76,209,40,106,42,90,173,204,52,15,163,244,17,
147,104,115,215,79,249,107,47,98,177,200,236,48,212,154,186,237,13,191,238,120,24,102,144,119,2,25,166,255,0,218,89,
68,211,81,52,127,65,234,168,153,3,241,154,8,112,56,88,236,113,179,78,249,107,35,109,101,59,68,210,135,212,66,232,
159,191,142,211,97,196,11,119,43,115,81,153,180,178,58,137,178,53,141,49,66,35,129,173,7,247,184,190,43,67,27,195,
72,0,0,56,4,176,56,56,237,102,21,131,82,203,138,226,85,81,82,67,68,230,203,37,91,228,112,108,68,56,0,124,
80,73,58,136,27,115,242,21,72,104,98,25,214,189,187,210,182,106,249,152,36,116,180,144,55,194,231,155,243,90,210,94,
247,11,106,109,184,247,4,7,226,14,156,179,212,93,35,244,213,141,230,90,74,105,168,240,224,230,81,97,244,147,52,53,
240,211,194,209,27,3,128,216,56,233,46,112,31,132,226,169,15,3,130,96,245,184,230,98,162,193,48,248,186,218,202,249,
227,164,129,159,42,71,184,53,163,210,66,3,250,111,151,233,241,124,173,136,86,101,161,75,132,156,191,129,178,10,12,18,
174,6,158,180,199,11,3,30,217,33,117,218,70,177,35,186,203,248,250,239,107,40,100,109,98,78,174,204,121,174,166,76,
66,22,232,107,26,249,170,34,179,35,137,156,0,183,224,240,22,239,10,18,231,158,155,16,169,166,196,113,26,24,43,11,
228,130,102,178,119,176,19,125,109,212,199,106,225,114,221,206,247,28,192,186,168,172,181,19,42,13,43,235,171,165,148,80,
97,173,118,33,86,109,168,54,158,22,153,36,189,246,62,43,30,44,121,144,132,63,157,121,167,31,170,205,153,223,23,204,
213,206,113,171,197,42,230,172,144,57,218,172,100,121,117,175,221,123,121,147,132,112,31,186,50,62,102,169,175,201,57,114,
162,88,117,210,63,47,80,245,19,70,239,25,221,92,34,39,49,215,231,170,39,11,240,0,42,67,102,158,73,31,140,178,
184,64,198,75,80,68,114,62,50,3,154,26,9,104,115,184,144,9,60,123,237,197,66,154,213,216,165,78,25,156,232,240,
186,120,68,180,213,144,84,85,198,230,212,55,174,139,171,112,184,49,147,119,52,135,92,17,115,123,142,74,139,156,156,78,
189,209,79,28,30,29,79,80,67,204,146,210,198,242,95,76,231,110,4,128,139,106,45,241,133,139,182,227,190,202,3,231,
157,42,103,138,204,145,149,159,28,113,73,73,153,113,86,58,58,35,41,251,237,37,43,154,88,250,182,56,31,229,26,231,
71,25,219,99,43,134,218,80,135,200,58,7,203,112,230,46,155,48,217,171,203,217,135,96,172,147,27,172,123,99,47,180,
116,205,235,26,210,59,29,32,141,159,166,168,63,107,51,53,227,56,204,144,85,226,51,26,250,190,167,64,18,199,112,90,
28,92,64,176,185,1,206,59,155,247,236,160,54,112,138,234,113,52,210,215,83,205,45,52,110,117,100,179,117,133,211,57,
173,30,51,26,247,120,161,132,216,110,60,81,115,192,89,10,121,202,220,91,16,196,40,96,124,145,210,213,85,200,233,38,
113,138,86,200,29,169,197,218,89,110,67,96,14,219,52,109,193,1,225,243,142,103,204,120,87,67,153,171,27,162,196,107,
48,95,3,133,180,189,111,222,228,116,242,213,19,16,166,0,141,181,70,101,121,35,118,134,2,45,116,12,252,102,11,117,
233,45,46,35,97,222,154,200,126,239,203,209,83,100,12,23,47,229,106,220,58,139,16,164,192,176,168,226,125,36,193,209,
49,184,132,160,77,83,35,228,140,135,73,165,239,209,160,144,60,78,212,41,92,87,31,171,196,113,25,38,160,108,20,113,
23,178,120,224,163,139,70,157,59,232,184,187,159,25,60,65,36,216,184,19,194,192,114,169,49,200,168,155,13,70,47,138,
225,117,21,229,225,166,56,224,104,132,79,33,46,179,34,223,239,98,226,196,236,0,23,55,64,118,176,218,121,103,199,168,
240,248,89,35,230,169,171,101,59,32,110,206,116,133,192,92,183,158,146,65,38,214,13,191,4,23,63,46,123,161,179,93,
38,108,247,64,102,10,172,54,161,179,225,116,50,55,10,160,145,132,150,190,10,113,213,7,139,242,115,131,223,250,74,144,
249,66,0,128,32,8,2,2,80,30,163,163,188,171,46,117,233,75,0,202,113,106,3,20,174,138,153,238,111,22,176,187,
199,112,242,52,56,249,144,31,174,219,154,103,151,31,169,198,33,169,169,195,224,171,170,240,138,42,40,230,234,153,70,198,
55,68,13,15,101,136,123,35,99,27,168,158,58,172,44,86,37,44,220,106,163,25,170,124,24,123,97,112,158,178,56,250,
231,185,180,241,9,67,95,188,149,15,7,75,72,36,155,222,230,196,241,86,192,196,220,78,102,225,64,84,206,216,153,49,
99,164,4,233,105,59,233,4,115,60,72,237,178,164,53,241,220,86,10,188,22,179,27,166,166,100,16,97,56,117,69,93,
116,181,15,50,117,225,141,241,118,59,49,207,149,208,180,6,240,190,198,247,64,207,197,47,4,144,120,147,196,158,213,46,
15,81,209,214,41,134,96,93,41,229,252,91,26,140,205,134,65,93,23,134,198,28,70,168,28,237,50,13,136,252,7,59,
110,124,17,50,181,99,245,206,35,137,227,121,115,21,196,178,238,34,204,58,121,40,106,76,50,203,20,6,238,208,124,94,
170,75,219,75,155,165,219,11,217,214,219,116,184,70,10,12,102,169,248,175,190,49,68,35,153,174,210,102,13,15,112,213,
198,39,58,220,29,109,197,236,124,201,112,100,109,86,96,166,194,163,142,179,24,155,19,165,121,37,152,143,84,34,235,36,
181,228,166,118,145,97,44,55,13,36,124,102,185,174,27,94,194,154,56,189,86,17,133,80,76,232,95,139,75,52,144,9,
100,119,88,216,157,169,182,32,177,160,155,232,189,245,60,223,97,96,129,159,25,247,78,116,127,91,147,58,106,53,211,178,
63,5,204,116,48,99,176,77,17,212,201,29,51,7,92,65,31,243,67,207,233,14,213,76,79,49,208,94,5,135,102,14,
159,50,237,22,47,43,91,65,4,230,190,118,108,95,51,96,99,166,234,152,223,195,123,203,3,67,70,228,186,193,1,247,
236,55,21,142,173,238,142,2,218,153,72,14,113,124,68,89,206,185,33,195,229,92,184,22,242,185,185,80,204,205,140,99,
243,138,186,188,68,225,149,211,213,71,3,100,21,50,78,208,38,115,136,104,166,100,45,26,90,216,218,5,142,194,252,185,
168,67,212,244,101,139,81,225,217,136,230,188,126,42,186,137,218,205,56,123,156,116,117,14,117,195,220,89,248,78,22,210,
52,146,1,223,123,132,33,237,49,254,145,240,140,31,10,145,177,98,47,130,87,52,66,218,105,97,124,211,212,153,93,102,
245,113,13,222,246,238,226,73,26,70,253,129,80,124,247,19,198,234,43,250,198,178,150,109,96,90,25,141,217,96,108,11,
173,241,133,192,27,111,199,180,33,14,93,70,44,33,193,200,156,83,48,2,233,228,132,200,102,49,105,187,6,166,186,250,
53,92,144,26,110,224,219,158,8,83,75,27,171,173,195,113,51,71,137,3,5,77,14,170,99,168,176,26,98,223,25,237,
5,183,107,136,46,227,114,119,27,236,84,72,92,231,140,107,19,109,12,76,163,128,87,186,89,88,200,96,124,97,230,119,
56,128,27,168,238,26,73,23,222,247,60,149,41,90,90,202,140,31,2,170,195,106,169,41,240,163,12,175,146,166,150,157,
218,91,12,250,220,217,24,227,241,139,218,70,157,201,34,198,215,8,68,107,224,216,22,39,140,71,136,214,224,245,148,236,
130,6,182,74,170,167,200,35,165,138,224,248,242,202,108,216,219,96,117,57,199,134,192,23,16,8,30,15,166,30,149,240,
124,115,42,195,144,50,181,53,51,176,248,113,89,49,122,218,250,115,32,134,166,160,179,171,100,112,54,79,190,8,34,105,
112,107,164,58,156,92,77,155,176,84,135,196,73,186,2,195,130,140,206,37,128,80,216,145,96,46,165,204,146,45,165,99,
115,53,19,106,130,8,234,49,26,120,102,46,17,201,35,90,226,222,54,39,123,45,85,166,225,9,74,59,82,59,28,183,
13,12,70,38,149,42,183,81,148,146,118,219,102,245,216,217,197,105,105,104,177,169,96,163,235,29,11,109,164,202,67,143,
14,118,1,106,195,84,157,74,74,83,219,204,118,25,222,15,15,130,199,78,142,22,238,10,214,210,179,123,57,146,247,26,
75,121,212,142,40,75,38,111,224,173,46,204,84,13,181,239,81,31,235,5,199,197,187,81,155,230,126,227,184,200,32,229,
153,225,163,111,175,15,196,143,79,210,28,90,179,5,35,141,247,166,231,249,238,93,78,71,43,81,146,231,248,35,232,91,
234,210,210,204,168,73,250,63,249,72,212,201,17,143,127,234,128,23,62,10,239,215,106,221,155,203,248,49,233,248,51,172,
222,238,151,254,163,90,222,141,254,40,158,159,50,177,204,200,152,150,175,146,207,252,198,174,167,47,105,226,233,250,253,204,
250,14,235,160,225,185,236,93,248,163,248,226,121,60,143,30,188,245,72,64,248,173,145,199,230,149,220,231,14,216,73,122,
189,231,205,247,185,165,167,186,10,13,112,41,191,186,207,165,99,173,211,148,177,33,107,94,153,255,0,82,242,184,55,253,
166,159,74,62,249,186,88,91,38,197,175,250,114,247,31,44,203,145,95,57,97,141,28,231,31,81,94,191,29,47,236,213,
58,15,206,123,148,163,124,239,8,151,45,123,153,244,183,65,213,82,206,72,220,68,255,0,213,43,202,169,233,73,116,175,
121,247,218,152,117,74,149,70,249,50,252,44,248,203,221,120,0,28,218,2,247,41,107,63,43,84,149,233,217,113,30,187,
52,101,234,166,97,205,197,170,113,30,190,72,155,28,90,68,1,151,28,6,224,242,93,46,93,142,131,159,129,132,44,157,
222,219,159,76,221,150,229,113,20,240,171,50,196,98,52,229,21,24,219,65,71,83,212,181,167,193,218,121,188,61,141,56,
189,27,94,1,6,120,193,4,92,17,168,46,210,187,126,14,77,113,63,113,224,242,186,105,227,104,70,75,83,156,63,18,
62,141,136,81,211,22,214,1,73,79,180,114,240,137,187,120,167,185,121,138,21,103,230,222,79,106,225,103,221,51,76,14,
29,248,120,170,81,213,25,253,88,240,39,204,124,173,140,38,48,72,228,23,175,111,89,249,210,157,54,226,153,14,109,138,
169,146,80,177,66,60,85,110,107,113,212,87,159,5,77,118,42,64,89,26,236,69,144,150,45,101,46,100,145,191,130,52,
187,49,209,52,113,50,133,199,197,187,80,155,230,59,157,206,193,203,52,195,165,202,71,170,172,137,195,5,174,60,63,115,
187,246,46,158,148,151,133,135,73,244,108,117,22,176,24,151,252,143,224,120,155,11,128,187,251,159,37,73,94,199,99,48,
81,97,212,162,3,65,12,145,220,150,191,91,245,94,192,110,184,56,26,213,106,105,120,71,127,81,234,55,81,151,96,112,
138,155,193,197,171,221,59,187,222,201,117,28,66,54,93,129,228,90,43,100,49,104,132,37,130,183,32,33,8,69,172,168,
176,242,161,8,217,0,64,74,2,60,136,9,191,114,2,16,4,4,249,208,4,40,182,234,11,19,207,130,0,133,30,116,
184,44,198,234,120,29,164,5,139,102,200,67,74,73,29,124,127,9,131,9,174,138,8,101,146,70,190,61,100,188,11,222,
228,114,242,46,30,11,19,42,240,114,146,181,153,233,119,79,145,209,202,113,16,163,70,78,73,198,250,237,182,237,112,28,
131,178,230,30,105,234,58,24,20,208,193,142,71,53,65,34,54,181,215,33,165,214,184,32,112,92,108,100,37,42,78,49,
218,119,123,155,175,74,134,62,21,107,187,69,39,119,102,246,166,150,195,62,97,146,25,241,86,212,82,135,186,19,27,91,
172,176,180,106,23,219,112,181,224,99,40,83,209,158,219,156,205,212,213,165,95,24,171,225,238,225,162,149,236,214,189,122,
181,164,117,242,104,213,6,35,221,213,125,110,92,60,213,217,195,215,240,61,54,224,35,165,79,21,254,207,124,140,185,197,
154,112,186,45,184,204,255,0,213,11,12,169,222,164,250,23,188,228,110,246,158,142,19,15,253,82,252,40,242,180,114,54,
28,66,9,95,109,45,145,164,223,202,187,138,169,202,13,46,35,231,56,10,145,163,137,167,82,123,20,147,237,58,57,134,
174,10,202,184,31,6,139,6,16,116,219,183,154,226,224,105,202,156,90,145,222,110,171,27,71,23,90,156,232,219,99,217,
211,194,113,172,185,215,60,181,139,91,197,178,134,105,106,54,165,162,116,84,145,207,114,117,242,183,5,166,53,116,164,226,
118,53,178,247,74,132,106,223,105,177,130,83,208,84,227,13,135,19,157,240,211,104,115,139,218,108,110,6,203,94,46,165,
72,83,189,37,118,115,55,59,132,193,226,113,170,150,97,55,10,118,109,180,236,245,45,92,12,87,197,75,6,43,81,21,
28,134,72,24,242,216,222,77,238,60,169,70,83,149,56,202,106,205,237,50,204,232,225,232,98,234,210,194,203,74,156,91,
81,119,189,215,73,235,178,107,93,38,94,169,219,111,10,255,0,64,93,46,106,237,90,61,31,19,233,123,129,132,170,101,
181,127,238,127,197,20,207,52,251,225,87,225,213,73,250,193,101,147,207,251,206,149,238,53,111,141,132,179,193,127,76,253,
232,217,232,230,54,10,236,68,115,234,163,219,244,138,213,158,201,232,83,124,236,231,111,81,74,62,51,138,92,58,49,247,
179,137,158,152,225,158,39,22,216,197,31,234,174,126,76,215,138,46,151,239,60,166,249,48,146,207,234,255,0,76,63,9,
232,178,36,5,249,109,196,142,21,47,250,154,186,188,230,118,175,234,95,19,220,239,105,134,115,202,219,126,146,94,232,154,
253,34,198,27,85,133,139,127,37,32,255,0,48,91,178,41,94,53,58,81,192,223,90,150,141,108,31,244,207,222,142,167,
70,236,62,240,215,92,109,225,35,245,2,225,231,239,248,176,232,248,158,135,122,72,219,47,196,47,250,159,241,70,78,144,
197,240,90,47,251,65,253,71,44,50,55,252,89,244,124,81,200,223,82,55,192,97,255,0,175,254,50,52,58,61,103,223,
177,49,253,152,255,0,106,228,231,143,85,63,89,211,111,89,79,248,152,181,205,15,137,209,207,227,78,77,183,253,76,127,
181,113,114,71,124,79,169,157,238,249,235,71,35,255,0,242,67,226,120,76,184,42,91,153,169,170,96,163,168,170,16,59,
172,145,144,52,23,6,218,215,220,142,213,232,177,250,46,132,161,41,37,125,74,231,199,55,40,171,199,53,163,94,141,25,
84,84,222,148,148,85,221,182,95,91,92,44,239,230,241,83,93,29,53,89,194,43,169,163,136,22,190,73,227,107,69,201,
22,220,18,186,220,175,66,147,148,60,34,109,241,51,218,110,234,53,241,209,165,137,120,74,148,227,4,211,114,138,91,90,
182,180,217,228,29,21,202,238,212,143,152,74,133,217,232,168,234,240,216,58,57,175,162,146,102,138,201,36,37,145,105,55,
118,237,181,182,238,43,172,171,74,172,177,176,168,151,154,184,122,207,113,128,199,96,40,110,99,19,132,156,210,173,38,237,
27,59,189,113,181,181,91,129,240,158,106,19,170,113,251,23,105,61,72,240,120,119,165,80,171,152,65,85,51,92,233,180,
202,186,51,123,110,178,76,215,42,110,246,40,88,178,76,212,224,72,136,147,110,74,105,23,193,113,159,178,253,196,25,123,
9,195,89,142,230,220,80,196,236,67,21,15,193,112,154,98,62,249,52,112,134,79,88,230,242,176,15,129,166,246,226,71,
114,221,23,168,235,177,17,73,217,51,245,30,47,79,91,215,178,73,48,198,178,153,237,210,202,199,75,172,3,242,52,139,
88,218,252,86,103,24,225,213,211,215,212,80,136,40,100,129,130,43,151,189,141,2,229,163,153,226,64,28,123,202,3,133,
224,120,124,152,126,36,252,68,186,230,130,161,140,44,97,145,141,188,100,92,183,227,63,99,226,128,56,149,10,121,92,111,
16,131,32,123,153,113,252,249,128,77,6,19,136,211,209,182,142,154,72,225,105,47,116,205,48,182,33,125,193,38,82,251,
222,224,194,120,240,84,197,159,206,250,215,8,195,99,105,189,185,170,70,125,123,220,209,79,53,55,76,76,206,7,44,214,
227,172,203,144,248,108,84,208,120,173,240,151,185,177,64,100,127,224,128,231,151,223,181,128,40,93,167,244,166,139,46,199,
91,134,59,20,142,237,18,60,104,138,169,166,39,105,54,189,237,123,58,196,218,215,4,132,176,62,85,157,178,108,51,116,
159,133,99,88,94,51,91,67,71,132,211,200,209,21,36,239,138,106,233,222,224,7,92,224,108,232,90,223,139,24,26,139,
156,119,0,169,98,152,105,176,241,11,6,23,71,13,61,43,26,12,81,193,51,132,81,178,219,105,3,183,184,241,231,123,
42,15,158,116,237,156,177,76,155,238,91,199,240,167,98,12,190,97,175,102,19,12,109,177,112,0,9,106,94,194,0,241,
92,193,19,93,218,94,54,84,140,252,27,115,215,23,15,50,16,253,179,209,77,117,67,253,206,153,6,170,158,106,33,49,
130,186,142,118,58,48,233,164,20,245,101,209,134,147,189,128,168,55,104,182,173,187,16,168,245,120,166,107,166,126,29,37,
28,24,54,16,220,69,242,93,174,167,143,76,212,237,2,229,197,128,241,63,131,126,87,54,178,128,249,118,33,83,152,227,
233,70,44,74,178,165,149,80,84,51,170,130,156,211,177,146,69,166,55,57,140,107,90,5,193,5,228,61,166,207,220,157,
194,1,73,135,225,216,77,94,37,155,241,202,234,154,92,23,9,164,101,70,32,200,174,31,83,168,218,42,72,239,241,100,
153,194,195,228,183,91,255,0,5,81,115,243,78,117,205,216,190,121,207,152,150,104,198,158,211,91,93,46,183,50,61,163,
137,128,105,100,76,28,152,198,134,181,163,144,104,66,31,117,247,62,25,178,223,71,56,174,55,6,30,37,175,204,85,109,
195,33,240,134,19,25,162,167,2,106,146,45,190,242,190,153,164,240,0,20,7,216,41,177,41,223,86,69,73,166,99,45,
161,162,47,21,160,30,44,237,55,230,121,165,202,139,213,230,92,111,12,118,154,58,138,156,49,145,62,90,87,72,232,131,
29,41,32,181,240,187,80,45,210,3,172,89,110,96,158,1,75,148,243,180,52,216,30,23,149,113,79,10,196,95,20,140,
165,215,69,77,3,244,54,165,218,172,225,35,175,226,48,54,228,219,119,108,132,62,119,238,128,205,84,210,244,67,147,178,
182,27,80,4,88,149,85,86,98,168,166,13,13,234,24,45,75,75,30,219,144,214,71,51,131,157,185,235,46,80,90,236,
249,103,67,184,28,24,215,76,248,52,88,133,92,52,152,125,20,142,197,43,42,231,136,203,28,48,211,48,204,231,61,131,
119,52,232,3,72,227,123,115,85,16,250,52,221,34,226,216,141,100,242,87,182,145,149,21,51,186,103,205,75,6,135,52,
185,229,206,0,184,155,2,92,72,60,71,11,133,10,122,19,86,218,140,54,154,150,135,21,174,100,50,180,186,162,150,87,
106,123,30,29,97,247,192,209,118,63,227,8,219,176,224,73,186,3,106,58,186,104,132,80,70,218,147,86,231,150,186,161,
210,51,169,44,104,253,239,69,181,7,131,190,230,195,97,101,1,234,48,206,144,49,202,28,43,24,199,171,241,42,120,232,
178,150,29,54,32,40,97,134,24,1,171,183,85,77,171,72,235,53,62,121,216,247,29,94,54,139,145,181,149,12,252,91,
82,231,57,247,123,139,156,119,115,137,189,207,50,169,12,8,9,177,66,216,155,110,165,203,97,167,154,92,104,139,108,151,
46,137,54,217,75,150,218,143,187,251,154,41,224,193,241,188,199,159,241,10,25,42,169,240,122,15,123,224,234,165,234,95,
29,77,118,168,90,246,190,198,197,177,137,221,176,39,185,100,107,62,151,142,87,55,19,173,167,159,11,194,240,252,50,137,
181,50,186,56,92,231,206,237,14,22,142,55,56,105,36,49,163,202,73,39,97,178,133,56,145,85,84,67,69,72,202,137,
36,107,3,92,72,105,211,19,28,126,53,128,216,95,109,247,54,176,64,115,177,12,193,70,49,103,211,62,122,218,186,118,
136,204,4,48,70,27,57,253,241,174,36,151,105,27,233,32,93,199,177,46,12,61,32,99,216,134,31,238,110,196,27,36,
52,244,240,230,92,106,10,58,120,223,78,122,201,97,163,97,154,103,181,231,125,61,108,176,48,139,88,150,158,97,84,67,
243,140,132,2,108,177,69,101,25,251,224,23,176,59,21,145,15,212,82,226,85,152,246,17,149,243,85,30,43,11,164,198,
176,184,153,89,53,73,121,240,122,170,80,41,166,96,143,226,185,206,17,197,37,238,7,223,5,249,40,82,103,142,105,107,
92,217,68,179,70,116,51,76,151,107,92,230,220,53,218,27,102,151,120,196,13,175,186,133,50,195,85,82,250,184,48,209,
93,85,71,71,21,78,170,134,198,224,224,201,27,226,56,182,7,89,175,33,183,105,46,32,241,28,149,33,163,136,230,158,
181,178,138,152,124,2,174,55,190,23,211,74,214,150,134,182,228,57,175,248,175,97,110,247,177,62,132,22,55,122,73,160,
103,72,190,229,10,60,203,135,98,206,198,166,203,14,19,245,236,15,251,212,18,185,145,84,194,67,183,187,31,224,207,7,
129,107,201,27,93,82,31,151,160,116,244,213,140,158,154,71,199,44,78,15,100,145,184,181,205,35,112,224,70,224,142,55,
81,180,182,153,66,18,155,180,81,250,115,163,174,148,240,220,253,78,204,191,156,43,40,240,204,218,225,162,155,25,169,34,
42,124,88,240,234,234,93,194,41,206,192,76,124,73,54,18,88,248,229,113,107,30,174,170,57,48,236,195,30,13,137,80,
215,197,95,60,206,129,180,140,137,129,241,189,128,23,151,235,32,48,52,88,146,46,77,197,184,221,68,70,142,214,35,129,
10,105,230,166,165,158,161,208,189,172,115,93,171,171,241,64,228,210,46,223,24,113,218,192,91,141,202,162,231,141,196,179,
3,112,188,118,76,34,174,178,54,120,68,66,162,6,57,231,174,18,180,144,247,151,19,96,211,203,157,193,226,128,230,226,
216,240,138,163,171,194,49,8,166,142,102,7,59,83,195,58,162,119,210,72,59,56,129,191,33,231,64,109,10,92,118,108,
169,73,140,55,13,170,240,25,231,125,60,115,71,27,222,215,77,19,65,115,64,0,236,4,151,29,160,155,240,70,3,114,
174,103,57,118,89,232,50,166,46,116,185,172,138,244,19,54,50,92,240,45,168,55,110,55,32,113,227,201,1,218,172,194,
235,112,28,190,199,226,57,90,108,58,74,72,137,117,84,145,203,15,94,93,177,123,132,164,6,141,236,44,6,219,241,80,
170,239,97,241,236,45,244,88,44,248,174,41,158,49,247,65,67,4,206,16,80,82,78,217,241,10,231,184,106,107,99,189,
218,214,1,109,83,62,225,160,144,3,220,108,174,210,61,71,143,206,29,39,227,153,167,13,110,3,77,28,88,46,91,137,
253,100,88,45,11,156,34,115,185,73,51,137,213,60,191,219,121,61,193,163,101,72,120,126,119,64,72,10,92,169,23,104,
42,27,98,139,128,177,54,168,151,107,118,88,182,109,140,53,22,210,73,10,92,207,68,216,161,145,144,98,148,210,74,240,
198,54,70,151,23,112,2,235,93,104,185,83,146,91,108,115,178,218,176,161,139,165,58,142,201,73,93,190,147,103,22,154,
158,163,24,123,233,228,108,141,45,111,140,222,23,178,211,134,132,161,77,41,43,28,252,239,17,67,17,141,148,232,201,73,
89,107,93,6,155,162,36,45,234,71,87,42,45,155,149,45,108,213,29,96,132,68,11,64,12,2,220,5,174,180,211,110,
42,215,185,218,98,227,26,213,52,212,52,117,45,86,182,197,110,211,163,151,105,42,31,143,210,207,79,71,53,80,167,145,
179,72,216,173,112,208,123,200,92,92,117,88,170,50,140,164,149,211,74,231,119,185,124,13,121,230,52,106,208,163,42,158,
14,74,77,70,215,73,62,118,150,211,183,159,60,50,178,166,28,76,97,181,48,82,195,24,137,206,148,180,89,197,198,219,
2,74,224,100,222,14,156,93,45,52,228,221,245,95,139,160,245,219,229,172,86,46,165,60,195,197,229,10,80,138,139,114,
209,218,228,237,169,73,179,91,32,89,249,146,164,91,249,169,253,118,173,185,214,170,17,233,248,51,174,222,195,207,205,42,
255,0,219,127,138,39,175,205,208,95,33,98,4,124,150,126,187,87,75,149,207,251,100,61,126,230,125,67,119,88,111,254,
157,197,62,104,254,56,158,59,33,179,78,121,165,27,254,247,39,234,174,243,56,119,194,203,165,123,207,149,111,115,13,12,
250,151,244,207,240,159,72,204,45,3,42,98,95,246,119,253,75,203,224,127,196,67,165,31,117,221,58,255,0,210,49,95,
246,229,238,62,89,150,155,124,235,134,113,218,111,244,149,235,113,239,251,45,78,143,137,249,243,114,48,190,123,132,254,191,
248,179,234,85,177,127,195,234,28,7,242,79,253,82,188,141,41,121,241,233,94,243,244,70,97,67,251,53,86,185,50,252,
44,248,132,17,13,112,234,225,169,188,124,161,123,233,203,83,245,159,145,176,212,83,149,59,241,199,222,143,168,103,141,45,
201,213,122,11,79,143,31,2,15,225,47,37,147,221,226,99,126,127,113,250,27,124,109,24,228,117,180,26,219,14,46,81,
243,108,53,142,126,61,64,59,106,99,253,112,189,86,33,218,148,250,31,184,248,38,81,7,83,49,195,47,250,144,252,72,
250,205,101,54,154,122,231,145,252,140,191,170,87,141,165,83,92,23,58,247,159,165,177,248,77,26,120,137,190,77,79,194,
207,142,91,76,67,111,193,31,82,246,251,89,249,99,232,193,116,27,248,213,46,21,79,65,67,46,29,81,36,146,202,219,
204,215,56,16,211,96,118,236,220,149,199,194,84,173,57,205,85,86,75,97,220,238,135,5,150,225,240,248,106,152,26,141,
206,107,207,77,167,103,100,245,106,213,173,179,144,214,221,132,174,99,103,155,140,46,174,84,139,21,146,102,169,43,50,154,
119,86,230,183,18,241,128,37,105,117,128,212,47,127,42,143,97,157,52,148,150,151,26,247,157,204,213,81,73,83,136,194,
104,234,33,149,173,105,23,140,220,13,215,95,151,66,112,131,211,77,116,158,195,118,120,172,54,39,19,79,197,103,25,36,
159,209,233,53,50,243,73,205,88,120,255,0,156,63,106,221,142,127,217,231,208,117,155,149,133,243,140,50,254,116,122,252,
80,6,229,250,251,13,252,29,223,88,93,46,29,222,180,58,79,167,103,49,81,203,113,54,228,63,129,243,230,181,207,144,
53,141,115,141,239,102,139,149,233,27,73,93,159,19,132,101,57,40,197,54,249,181,158,135,51,79,71,85,77,3,168,76,
146,6,57,197,231,170,115,64,4,0,55,33,117,185,124,39,9,53,83,85,249,209,238,55,95,136,195,98,169,83,150,18,
239,69,187,249,178,86,77,43,107,107,140,243,160,46,204,240,169,23,130,17,53,92,81,56,144,215,189,173,36,114,4,172,
103,39,24,182,184,13,216,106,10,181,104,83,150,198,210,235,102,222,53,135,193,135,98,126,15,78,247,185,154,3,174,251,
95,159,103,145,105,194,86,149,106,122,82,218,118,123,161,202,232,229,216,191,1,65,183,27,39,175,111,15,17,205,34,197,
114,142,133,160,80,198,196,42,66,10,16,42,2,132,5,80,55,64,45,222,128,89,0,230,128,1,186,21,34,84,185,108,
16,4,1,66,216,144,46,134,73,25,233,97,150,162,182,40,32,104,116,142,112,13,4,216,19,199,138,215,82,74,17,114,
150,195,151,131,195,212,196,87,133,26,42,242,111,87,1,221,204,109,173,171,17,226,19,211,67,4,113,180,69,102,204,30,
73,36,144,186,252,3,167,78,244,162,219,111,94,203,30,195,117,145,197,226,244,49,181,169,198,17,138,81,213,37,45,109,
183,204,121,226,213,217,92,241,46,7,164,202,64,181,245,250,92,71,222,153,192,255,0,105,117,121,158,181,14,151,238,61,
222,225,188,201,98,108,254,172,127,17,185,153,181,191,46,197,169,206,35,194,70,196,255,0,100,173,25,125,149,103,209,241,
59,77,216,57,203,44,133,222,175,8,191,11,50,228,104,181,210,98,118,23,32,195,245,185,99,156,74,210,167,235,248,28,
141,238,40,233,209,198,91,142,159,252,141,172,237,78,27,151,233,36,55,212,218,146,209,217,187,55,250,130,211,148,78,245,
164,185,190,39,99,190,30,21,44,182,132,222,213,81,174,184,235,247,35,203,229,215,211,199,154,169,29,82,248,153,16,46,
37,210,16,26,60,83,198,235,182,199,41,60,60,148,54,243,116,159,61,220,173,74,20,243,122,18,196,52,163,119,119,43,
37,244,94,219,234,54,243,116,148,83,87,210,154,41,169,229,180,71,81,132,130,7,141,206,203,78,89,26,145,132,188,34,
107,95,9,217,110,230,174,18,182,34,143,138,78,50,243,93,244,90,124,60,54,60,248,11,178,185,226,212,75,181,151,43,
22,205,176,133,206,254,35,76,232,176,42,87,124,171,125,75,175,161,81,74,172,145,236,179,92,36,169,101,244,101,199,220,
83,44,208,193,91,143,24,234,34,18,49,177,57,218,79,109,194,203,48,173,42,116,111,7,103,115,86,228,50,218,56,220,
197,194,188,116,162,162,221,186,140,25,138,150,26,44,201,81,77,77,31,87,27,67,72,104,229,118,130,126,181,158,6,164,
170,208,140,166,238,245,251,206,38,234,176,84,176,89,165,90,20,35,163,21,163,171,166,41,158,199,32,51,94,91,169,219,
249,209,253,70,174,147,59,118,175,30,143,139,62,163,189,132,52,242,186,223,247,31,225,137,143,164,17,162,108,49,163,143,
85,39,214,22,89,38,181,81,243,163,78,250,75,66,166,14,43,147,63,122,51,100,204,23,14,174,192,221,87,87,65,28,
179,137,220,209,35,175,112,0,27,108,123,202,195,53,197,213,165,87,66,18,178,178,212,114,119,191,220,238,7,29,151,188,
86,38,130,148,212,228,180,157,239,100,150,173,77,113,179,83,60,225,88,126,29,37,3,168,233,25,11,164,18,107,45,189,
221,107,90,247,242,149,187,39,196,212,172,166,167,43,218,199,91,190,62,75,130,203,103,134,150,22,146,131,146,157,237,125,
118,181,175,118,246,29,190,143,192,57,106,75,183,249,203,254,166,174,191,59,254,253,116,47,137,235,55,174,87,202,165,255,
0,114,94,228,106,116,143,77,35,102,194,165,115,11,90,246,73,164,145,199,198,11,145,145,74,209,168,186,14,155,125,88,
41,86,194,219,129,75,222,153,222,232,238,146,221,31,215,85,219,97,136,182,59,249,98,191,236,92,108,241,222,164,122,62,
44,237,183,173,122,52,107,83,227,119,236,138,52,179,243,67,176,74,94,234,143,244,57,99,146,187,85,151,71,197,28,237,
243,98,165,128,163,253,127,241,145,169,209,252,100,28,69,231,135,222,199,214,183,103,110,234,11,164,235,55,176,166,227,44,
84,159,14,135,196,221,207,208,185,249,64,216,127,56,140,253,107,70,75,43,98,125,76,237,183,205,162,234,100,173,46,92,
62,39,7,163,234,98,49,170,178,71,8,7,235,5,216,231,117,63,133,30,159,129,227,183,174,194,53,143,174,223,33,126,
35,210,231,81,163,38,205,223,44,118,249,203,171,202,93,241,43,161,251,143,123,190,23,153,145,212,95,205,15,196,124,181,
239,176,32,11,147,176,11,214,164,126,118,169,61,86,91,79,169,136,228,134,10,120,8,44,44,137,173,45,28,136,106,242,
23,82,114,151,27,103,232,168,210,169,70,157,42,47,85,162,149,184,172,143,146,196,210,29,206,251,175,103,38,126,107,163,
6,153,182,234,10,150,225,236,174,115,0,129,242,24,218,111,185,35,142,221,139,74,173,23,55,77,109,218,118,51,203,107,
199,13,28,92,151,153,38,226,181,235,186,230,226,231,48,186,62,219,249,214,106,71,22,116,248,202,104,222,203,43,154,93,
61,102,196,52,21,82,141,81,193,35,173,184,179,73,186,105,43,153,188,60,180,116,154,212,127,66,176,121,228,232,171,161,
124,135,129,186,150,159,6,159,15,194,226,117,92,117,49,216,154,186,128,37,156,184,143,24,186,229,183,3,133,172,120,5,
205,92,71,151,156,180,164,217,167,153,186,77,174,174,199,70,1,135,226,205,53,144,83,26,234,150,210,73,170,88,218,118,
235,52,159,138,219,88,234,181,247,225,101,77,102,198,76,206,184,150,33,131,98,56,93,69,99,38,16,193,166,146,121,90,
31,36,110,55,190,167,94,207,2,196,248,201,112,122,108,34,185,248,166,3,239,204,148,205,16,49,253,71,90,199,105,100,
146,13,174,219,110,1,225,182,224,131,110,73,96,126,103,247,78,230,201,160,202,185,119,32,64,247,69,5,85,84,216,252,
208,182,55,68,214,52,23,83,192,219,56,234,36,185,179,200,75,184,234,105,0,33,15,202,117,77,18,214,56,48,130,6,
193,46,45,115,247,175,184,255,0,42,99,153,111,161,152,241,105,176,138,31,123,243,100,147,85,73,136,245,207,101,80,109,
60,141,134,8,26,203,88,180,184,205,38,162,120,14,219,42,67,239,121,135,62,225,89,119,222,236,180,250,167,197,37,75,
102,170,137,142,140,151,245,108,104,14,45,107,65,210,205,110,107,65,54,104,115,173,125,144,30,7,27,204,38,40,24,41,
3,169,102,137,250,221,81,27,190,252,247,142,32,63,131,27,220,222,237,212,40,202,153,118,191,31,192,227,134,147,9,169,
115,90,217,30,217,89,25,124,48,181,160,186,197,219,157,68,220,54,219,186,232,83,242,47,186,195,21,99,58,86,164,202,
17,205,83,41,193,168,163,125,103,92,231,128,42,231,99,100,123,68,100,217,154,25,213,71,97,191,136,111,186,166,39,231,
241,33,213,201,1,250,191,160,106,234,26,158,128,25,78,42,48,230,226,88,118,63,80,214,199,61,100,16,56,195,53,60,
47,14,61,107,219,226,137,34,34,227,107,148,6,124,203,136,225,184,30,102,53,181,185,207,6,115,164,137,176,10,72,241,
74,122,166,189,250,139,155,44,143,99,201,210,214,146,203,95,115,196,217,75,21,30,99,28,198,48,202,202,49,91,62,126,
192,37,172,138,118,212,69,37,70,35,215,200,92,222,1,218,26,226,90,65,45,176,32,1,201,44,46,120,222,153,58,70,
195,241,138,124,51,33,229,60,67,194,242,230,12,227,52,149,141,107,152,49,58,231,139,73,81,103,0,68,109,22,138,38,
187,112,198,147,197,229,82,31,39,107,154,93,174,215,182,246,88,162,179,247,4,244,7,42,116,121,148,178,40,116,148,48,
229,136,32,172,169,154,145,230,25,101,174,123,69,68,189,108,163,198,44,108,146,52,117,98,194,241,130,111,193,100,75,28,
28,229,140,227,152,173,25,21,20,88,145,139,23,235,155,85,140,108,199,0,72,212,230,146,60,103,56,248,183,3,96,118,
42,20,224,71,62,37,61,85,68,50,200,36,168,168,115,220,227,36,32,185,175,120,211,169,162,251,184,109,110,215,113,190,
200,13,28,79,0,197,49,44,33,216,70,102,167,168,21,209,84,154,25,41,29,35,99,123,234,26,116,2,240,194,119,26,
153,177,181,238,73,65,99,227,253,45,75,131,71,210,198,39,134,101,234,26,74,74,12,48,199,134,48,82,146,89,51,224,
96,142,73,110,73,185,124,141,145,247,239,10,132,122,174,138,242,238,39,23,69,153,155,57,182,170,58,90,58,154,136,112,
23,234,115,24,102,136,254,232,156,2,226,13,128,138,0,116,220,157,96,115,64,118,164,126,31,83,140,193,86,236,42,158,
0,24,214,189,180,196,197,214,185,173,35,89,39,80,15,118,206,113,2,196,131,176,186,128,235,225,146,97,46,130,181,181,
243,212,183,77,4,143,130,58,55,186,57,93,81,169,162,50,95,164,134,176,56,151,145,196,134,216,90,234,3,159,28,45,
165,171,124,148,176,134,206,226,106,12,218,181,57,239,189,245,19,198,228,220,220,246,133,65,206,207,212,216,6,15,208,5,
21,126,28,193,225,185,175,21,147,198,124,126,56,134,138,226,71,18,73,32,58,121,172,55,220,68,79,30,2,51,225,79,
248,214,28,149,0,5,25,148,85,203,134,172,110,109,140,75,105,218,234,92,217,160,8,66,88,169,85,24,178,26,11,159,
164,27,21,146,53,73,159,168,242,6,25,54,5,208,94,88,194,70,27,95,80,252,114,169,248,221,124,241,83,189,241,211,
135,187,193,233,3,220,208,69,244,69,80,240,9,22,235,110,171,48,59,173,141,142,164,46,192,176,220,67,50,65,36,110,
111,95,73,20,141,138,138,165,178,57,174,96,116,65,194,161,186,67,120,150,89,196,219,101,11,99,200,123,225,77,139,103,
25,50,213,45,52,149,152,180,52,238,104,164,112,0,83,189,174,187,128,212,230,180,72,7,27,220,110,121,240,3,87,20,
203,211,83,210,214,67,152,5,21,31,132,177,204,107,29,138,210,198,95,111,194,7,172,54,45,216,142,211,183,4,7,133,
233,134,183,9,165,155,44,229,12,39,21,135,23,247,151,7,143,195,49,56,165,235,133,85,101,65,51,204,67,245,16,67,
3,227,136,91,250,178,155,72,124,184,146,78,234,130,192,89,215,82,229,177,247,30,140,115,230,74,160,232,131,24,202,57,
198,182,174,134,165,152,148,56,142,11,91,5,35,170,132,93,99,58,186,182,190,48,230,130,11,89,19,128,38,218,218,15,
35,118,210,218,218,206,157,87,72,29,22,208,81,194,112,220,201,155,43,42,161,123,75,3,240,88,224,107,44,235,221,142,
53,46,32,130,1,23,28,66,150,33,122,126,151,178,29,105,173,196,243,4,89,199,18,198,103,150,89,157,52,126,9,19,
38,145,206,36,73,35,141,206,162,77,220,0,237,178,92,203,69,154,243,116,175,209,237,78,10,250,58,252,161,153,170,95,
80,27,225,68,99,20,172,142,77,172,224,1,166,115,154,15,13,141,192,182,232,28,89,212,203,189,50,244,97,148,114,238,
33,134,97,253,21,98,98,12,70,9,104,234,100,151,49,153,159,37,60,172,115,36,143,73,132,52,236,224,71,246,152,211,
201,84,195,131,62,17,139,210,123,203,77,21,19,218,69,92,205,18,205,171,140,108,63,21,135,191,153,243,5,194,161,85,
98,102,234,71,232,173,75,157,240,190,227,211,102,217,124,178,92,60,48,149,127,190,168,148,167,252,177,127,70,29,47,108,
189,75,128,226,9,28,95,114,118,236,92,211,203,35,237,121,95,221,31,155,50,230,15,73,79,83,128,229,92,195,87,73,
72,104,41,241,60,118,134,74,154,168,233,174,8,131,88,149,161,205,105,104,210,92,11,128,241,111,164,0,37,205,202,41,
237,58,21,158,235,110,147,101,32,209,80,100,220,58,64,110,217,105,178,252,14,115,124,134,77,105,115,22,146,56,117,62,
233,78,149,103,15,211,139,96,177,57,238,50,56,197,151,232,26,75,143,19,126,167,138,43,149,219,128,229,63,221,3,211,
14,189,113,103,154,234,119,106,213,122,72,97,167,223,183,196,96,221,93,70,23,104,211,168,233,211,166,58,183,19,81,210,
134,110,112,60,64,197,102,104,250,28,18,196,76,228,86,244,147,159,177,0,5,110,117,204,149,54,225,215,226,149,15,183,
165,233,96,217,231,103,173,171,171,169,53,53,115,201,81,41,226,249,158,94,125,36,160,78,198,35,33,112,221,44,27,185,
69,72,16,23,111,21,139,54,69,23,11,19,116,81,149,163,185,98,206,68,81,157,145,234,0,112,186,214,229,99,153,78,
150,149,144,44,210,226,222,205,145,59,137,83,209,118,58,216,12,58,170,106,29,199,239,66,223,56,46,30,54,118,140,122,
126,7,164,220,205,13,42,181,95,242,175,196,141,156,110,23,12,42,7,88,126,255,0,254,146,180,225,37,252,71,209,241,
57,251,161,160,214,18,155,254,127,248,179,79,9,140,203,142,209,66,209,119,58,118,88,30,227,127,216,185,24,153,104,209,
156,159,19,58,172,142,147,171,152,97,233,71,107,156,123,29,254,7,162,207,135,86,63,79,40,109,131,233,192,30,103,31,
106,234,242,109,84,100,185,254,7,185,223,45,233,102,52,170,37,182,30,233,62,242,217,4,56,226,245,159,220,15,214,83,
58,183,131,143,79,192,217,189,146,111,27,95,250,23,226,61,6,117,136,187,36,212,144,56,62,51,254,96,186,236,166,95,
218,163,235,247,30,211,124,58,14,89,13,93,92,48,252,72,243,189,30,64,126,232,234,137,252,88,254,184,93,150,121,63,
224,71,167,224,120,141,234,240,255,0,250,165,102,253,31,252,145,237,115,108,103,238,19,16,0,95,196,111,235,133,209,101,
114,254,213,7,251,216,125,87,119,48,255,0,208,49,49,230,95,137,28,14,138,40,69,95,72,241,198,90,28,5,21,83,
247,29,144,184,254,197,223,230,142,248,118,185,209,241,173,199,39,79,53,133,69,193,241,105,124,79,85,152,1,126,89,175,
3,240,169,223,245,47,53,130,118,175,7,206,143,186,238,146,26,89,78,38,63,201,47,113,243,172,157,78,101,207,52,13,
183,2,243,254,71,47,81,153,75,251,44,255,0,124,39,194,247,21,78,217,230,25,190,6,255,0,11,62,147,136,130,204,
38,166,195,249,23,254,169,94,78,134,186,145,233,71,223,243,86,214,14,179,92,153,123,153,241,156,185,12,117,121,151,14,
166,168,137,178,196,249,64,123,28,46,28,44,118,43,221,99,230,233,208,156,162,236,210,63,43,110,79,15,12,94,105,133,
161,94,42,80,148,149,211,216,213,158,166,125,58,191,43,224,21,24,107,203,240,170,118,117,81,185,205,49,2,194,13,187,
184,249,215,147,163,152,226,33,53,105,183,119,195,172,253,7,153,238,55,38,196,97,100,229,134,138,209,139,107,70,241,224,
230,181,253,119,62,107,129,68,31,152,240,214,158,117,17,253,119,94,171,25,43,80,168,249,153,240,61,205,209,83,204,240,
145,124,51,135,190,231,213,241,49,167,11,173,119,27,193,39,234,149,227,176,250,234,65,115,175,121,250,71,55,243,112,152,
137,127,36,255,0,11,62,32,210,92,99,14,224,75,65,243,217,123,230,173,115,242,45,55,165,160,165,195,110,219,30,167,
57,97,84,148,52,52,175,166,166,100,68,202,88,72,28,180,174,163,42,196,206,172,228,166,239,171,226,125,23,119,217,38,
27,3,135,163,60,61,53,31,57,173,95,210,121,200,105,100,118,31,36,224,13,13,120,97,238,36,19,251,23,105,42,137,
77,71,132,240,148,48,115,150,30,85,146,212,154,93,105,191,129,172,246,88,173,169,156,25,211,176,12,6,247,236,71,34,
42,119,185,140,183,198,4,240,4,94,235,59,154,28,53,166,246,106,61,118,104,169,164,126,12,214,65,61,51,254,254,210,
4,110,105,218,199,144,228,186,76,186,156,213,91,201,61,156,55,62,159,187,60,94,26,120,21,10,51,131,243,214,168,184,
236,179,226,224,57,153,82,54,205,156,104,90,69,236,92,225,110,208,194,66,229,230,82,113,195,79,213,239,60,254,226,104,
198,182,121,134,139,92,50,126,181,22,209,235,113,90,98,50,206,36,247,114,167,63,88,93,54,26,167,241,233,165,198,125,
43,57,194,63,37,98,167,46,67,247,163,200,101,152,200,204,209,16,109,104,228,253,66,187,188,194,95,192,125,43,222,124,
191,114,20,154,205,96,215,38,127,133,157,204,97,228,101,154,224,231,27,22,183,107,255,0,109,171,175,194,175,227,194,223,
189,76,246,25,245,70,178,172,66,111,129,126,36,120,163,109,59,46,244,249,54,167,176,207,135,69,37,70,45,12,49,22,
7,234,212,11,239,111,23,126,94,69,174,188,148,41,185,75,97,204,202,168,212,196,99,41,211,165,109,43,223,93,237,171,
95,6,190,3,165,152,105,170,94,246,98,19,24,0,54,139,76,101,199,180,223,112,184,184,26,144,87,167,27,241,235,59,
237,212,225,43,205,199,27,87,70,218,163,104,223,157,223,90,71,5,220,87,98,143,28,209,83,107,170,107,100,33,24,84,
129,80,66,16,32,30,116,22,27,40,9,64,44,133,58,88,124,49,62,134,165,207,166,100,142,27,7,58,247,110,199,130,
226,215,147,83,141,157,142,247,43,161,78,116,42,185,211,82,124,13,223,86,167,178,204,230,142,11,146,116,104,115,65,98,
108,130,196,128,134,105,27,167,12,168,110,14,220,72,152,186,146,237,22,14,187,189,29,155,46,63,140,69,212,240,92,39,
108,242,122,241,193,44,125,214,131,118,219,175,171,139,81,151,3,3,238,146,142,255,0,214,126,194,177,198,127,113,46,131,
145,185,200,175,41,208,191,43,224,206,254,62,209,247,54,235,31,229,153,251,87,91,130,127,199,245,51,218,110,158,11,201,
142,220,168,252,78,3,176,156,65,152,43,113,67,79,251,145,198,194,77,98,252,109,194,247,181,215,100,177,52,157,95,3,
127,56,241,114,200,241,176,192,44,197,211,254,19,225,186,227,182,203,222,215,213,123,29,108,162,221,83,87,255,0,116,207,
215,92,60,205,217,67,165,251,143,73,184,120,233,79,18,191,150,63,136,233,102,120,173,149,162,112,31,206,154,63,200,229,
196,203,165,253,161,244,124,81,223,110,202,141,178,136,63,250,139,240,200,205,209,243,47,6,40,45,199,169,250,220,176,206,
222,186,126,191,129,203,222,186,157,233,227,87,253,191,124,141,252,255,0,78,225,150,104,64,105,254,18,73,249,133,113,242,
73,175,15,62,143,137,219,239,159,134,146,202,240,201,47,243,31,225,103,27,37,211,253,227,17,46,99,93,188,127,25,160,
252,165,205,205,167,174,157,185,254,7,151,222,251,11,230,98,156,146,127,67,106,79,148,101,206,96,12,34,142,204,107,126,
254,238,13,3,240,86,25,78,186,147,215,193,241,57,27,191,73,96,168,90,41,121,239,129,114,79,51,134,97,85,216,189,
99,169,112,248,4,178,181,165,228,23,6,216,14,119,62,85,219,98,49,52,240,241,211,168,236,143,159,101,25,54,51,55,
172,240,248,40,105,73,43,218,233,106,227,187,177,71,64,250,106,183,193,48,13,145,142,45,112,6,251,172,148,212,226,165,
29,140,194,120,89,97,171,74,141,93,82,139,179,225,214,185,248,79,65,139,72,199,229,154,48,55,45,211,245,46,183,13,
22,171,204,246,217,229,88,203,42,161,110,11,123,134,83,195,233,170,221,87,52,205,152,62,55,53,173,116,114,185,150,4,
18,120,30,224,153,149,121,211,209,140,109,103,126,11,141,196,229,148,49,110,181,90,170,90,81,113,73,169,56,234,105,183,
177,174,34,217,199,13,163,162,117,20,212,209,200,31,56,127,88,231,200,231,151,90,214,227,229,88,229,88,137,213,83,140,
222,165,107,106,177,150,239,178,140,46,5,225,234,225,226,244,170,105,105,55,39,43,218,214,218,219,61,39,70,241,234,203,
149,68,254,52,127,81,171,171,207,229,106,209,232,248,179,222,111,73,75,75,44,172,223,164,127,134,37,58,65,167,253,211,
134,186,223,129,32,250,90,178,201,39,230,212,93,31,19,78,250,24,117,42,216,89,115,79,223,19,171,145,154,214,229,71,
255,0,218,95,245,53,113,51,135,124,66,232,95,19,209,111,113,29,28,162,95,247,37,238,137,204,233,22,39,63,222,201,
11,92,24,122,214,135,91,98,64,105,92,188,141,217,84,245,30,119,125,72,170,147,194,115,105,252,14,142,66,132,51,44,
188,246,212,191,234,11,139,156,202,245,215,66,248,157,238,246,148,148,50,169,255,0,220,151,185,29,142,150,155,27,178,126,
76,0,0,124,22,163,126,127,194,100,92,140,157,217,203,161,123,217,231,119,193,130,149,93,124,191,255,0,206,7,83,34,
71,12,126,231,220,64,54,197,199,31,128,222,219,219,193,164,90,115,89,94,90,255,0,123,78,203,112,20,149,58,246,139,
212,227,46,187,192,242,249,206,54,187,47,194,79,31,8,22,61,158,35,150,188,165,218,171,232,248,163,185,223,6,158,158,
2,159,245,255,0,197,155,89,7,8,146,76,179,140,226,45,123,67,105,223,78,215,52,157,206,178,240,45,243,86,220,218,
242,73,241,29,102,224,103,26,53,37,75,134,95,15,252,153,115,149,51,228,201,111,145,173,187,91,52,122,143,102,231,216,
184,249,83,181,100,249,153,221,238,241,105,229,178,135,243,69,245,51,131,144,161,46,196,177,9,24,210,68,116,237,46,238,
5,224,46,110,113,119,78,61,39,148,222,233,198,56,234,203,249,87,188,233,103,119,7,229,7,129,253,116,127,172,184,153,
70,172,66,232,103,167,223,18,211,201,167,110,84,61,231,204,29,13,165,102,173,154,94,219,147,229,94,173,75,83,177,249,
250,116,45,56,233,106,87,94,243,235,110,116,15,123,28,37,99,131,153,169,164,56,29,66,220,151,140,74,74,234,199,233,
153,78,140,220,100,164,157,213,214,181,175,87,7,25,242,102,198,208,69,151,177,114,103,230,168,82,138,119,71,123,16,195,
133,62,69,163,172,240,217,157,214,61,175,234,8,26,26,93,126,28,249,46,190,133,125,60,92,161,162,181,112,240,234,61,
150,105,149,44,62,231,232,98,188,52,158,147,79,67,86,138,114,190,206,19,206,155,184,112,11,179,216,120,102,220,145,146,
38,106,115,73,2,247,178,198,78,198,234,84,244,154,103,232,239,115,85,101,29,79,73,84,152,101,118,17,29,101,52,112,
201,93,89,52,241,26,131,5,60,12,50,188,198,193,185,113,210,26,7,107,130,194,130,114,153,201,205,230,168,225,28,184,
118,47,89,250,87,24,232,27,6,198,113,156,91,56,83,99,248,152,196,49,19,37,73,163,196,39,120,140,207,43,139,139,
157,32,5,236,13,107,128,12,104,183,136,3,174,187,99,231,109,112,31,157,177,156,145,138,96,121,205,248,77,99,161,134,
166,73,252,2,106,194,240,208,26,254,14,124,183,184,140,139,19,115,107,121,18,228,58,153,47,57,205,145,105,241,28,197,
139,253,206,215,77,48,240,113,83,44,186,24,105,227,187,70,147,9,241,158,235,92,60,2,118,86,225,158,199,162,254,155,
217,159,48,108,197,209,174,27,5,80,198,231,163,116,184,29,92,212,45,171,112,149,210,53,142,214,198,233,14,12,215,214,
7,184,55,96,73,4,141,196,63,39,116,235,157,163,206,61,63,102,60,90,146,94,187,14,167,152,97,180,15,105,241,77,
61,51,68,49,185,189,129,218,11,237,253,181,72,143,157,224,184,109,118,53,142,81,225,88,116,102,90,202,202,136,233,160,
140,113,116,146,56,53,160,121,200,64,127,92,176,186,60,47,41,224,24,23,71,109,168,163,97,194,40,27,79,65,75,16,
209,81,87,20,13,107,102,149,177,92,185,254,57,46,113,22,182,191,58,133,62,13,211,46,51,77,144,50,244,216,206,31,
69,137,213,99,25,138,74,150,187,16,196,164,53,69,241,198,214,217,178,74,109,162,8,174,116,66,193,98,73,38,231,116,
7,202,242,247,72,89,203,58,156,59,39,68,218,154,124,126,166,119,85,82,226,248,95,83,78,218,168,24,194,247,68,246,
205,226,23,1,197,163,115,164,11,18,133,76,253,69,209,62,63,142,228,250,188,122,131,21,154,49,78,250,55,98,149,18,
85,55,72,129,240,176,61,239,211,181,154,232,239,182,192,56,14,8,136,207,230,174,123,204,243,103,60,255,0,142,230,234,
210,227,81,139,87,205,92,224,227,114,222,177,229,193,190,96,64,243,33,15,38,66,160,150,184,180,240,7,202,46,128,191,
92,64,176,0,14,237,148,177,110,12,206,59,92,250,85,6,51,185,186,16,250,39,65,217,57,217,227,167,124,187,129,75,
65,81,93,71,225,30,27,87,79,79,17,150,73,96,129,166,105,24,214,141,201,112,102,144,59,92,16,31,176,38,195,122,
90,163,207,14,170,197,178,190,52,249,167,170,24,131,33,195,169,77,83,68,239,145,196,69,83,35,90,91,112,73,45,143,
118,183,79,141,123,44,110,83,204,99,180,153,143,30,204,181,216,134,45,131,215,201,81,168,83,61,242,70,75,32,17,221,
189,81,123,136,104,3,123,238,55,36,149,122,65,189,151,49,73,160,168,173,139,0,168,193,102,204,52,52,50,26,57,166,
198,169,3,35,187,155,27,156,248,228,126,159,189,180,184,180,222,229,214,118,224,32,62,99,151,112,232,250,62,207,56,158,
100,204,216,230,82,247,170,138,146,171,18,166,164,131,29,165,172,154,190,166,56,207,81,76,230,70,247,27,186,71,181,215,
183,6,157,213,37,207,204,238,14,116,197,250,238,73,212,79,27,148,22,62,238,49,124,133,79,209,182,82,193,225,206,216,
76,126,244,208,75,61,84,38,154,165,242,205,93,84,225,36,198,194,61,3,171,99,33,132,58,247,58,9,225,100,7,54,
159,51,228,105,224,124,21,121,168,211,71,4,128,181,209,97,114,203,37,70,220,137,115,108,209,194,196,241,36,168,91,152,
48,204,245,146,41,160,169,117,78,39,152,222,250,137,27,35,161,130,146,49,24,45,6,192,7,73,107,11,155,18,46,128,
207,131,244,187,150,112,108,199,13,107,240,10,220,78,142,25,92,227,75,85,213,55,174,105,27,18,224,78,151,115,218,226,
224,121,21,7,149,233,83,164,26,108,253,142,225,111,195,40,42,240,252,43,9,195,153,65,71,75,85,59,38,144,120,239,
150,71,185,204,99,65,46,146,71,30,3,107,14,72,15,159,141,202,16,187,70,203,6,110,138,46,20,54,162,196,169,99,
54,202,149,76,25,82,170,48,103,87,46,97,135,17,199,163,107,142,136,32,6,162,119,218,225,172,110,231,143,111,15,58,
226,99,177,30,6,147,107,107,212,186,89,232,119,43,147,249,79,48,140,39,170,156,60,249,190,40,199,91,219,171,94,197,
210,119,171,58,92,233,30,179,4,110,2,115,214,99,143,6,137,134,24,112,232,171,228,142,6,68,110,3,52,52,128,69,
141,172,71,5,202,167,13,8,168,157,6,54,186,196,87,157,84,172,164,219,75,154,250,182,30,78,44,70,178,26,111,7,
138,174,118,67,125,93,91,37,115,91,126,219,3,101,153,198,53,250,205,201,62,49,59,155,238,168,40,231,92,240,3,200,
16,132,32,44,6,202,54,100,145,5,16,101,196,132,48,55,177,44,20,181,88,135,58,252,144,151,2,87,3,178,88,92,
222,160,195,235,241,60,90,155,13,167,137,194,122,130,3,3,252,81,99,190,162,121,52,11,146,123,1,43,85,74,176,167,
7,54,245,35,155,133,192,87,196,215,134,30,17,243,167,107,95,86,222,30,139,107,191,22,179,216,228,108,169,225,152,132,
216,182,33,43,36,161,163,121,108,70,254,44,207,111,225,11,241,104,227,229,183,122,233,115,140,197,211,130,163,79,233,75,
177,119,179,233,219,220,238,65,99,49,82,204,113,154,232,209,110,220,82,146,225,254,152,237,233,178,227,60,110,53,92,252,
79,30,171,175,113,191,93,33,115,71,99,121,125,22,93,190,18,138,163,74,52,215,2,62,121,159,230,83,204,243,10,216,
201,125,121,54,186,56,59,44,115,194,228,157,49,54,119,97,66,235,51,210,209,85,214,204,33,163,166,150,162,67,193,144,
176,188,250,2,198,83,81,87,147,177,182,142,30,165,121,168,82,139,147,124,9,93,246,29,51,147,243,72,153,209,156,191,
137,106,105,177,29,67,182,43,141,227,216,127,72,186,206,238,91,148,206,83,179,194,84,246,31,113,212,167,232,211,56,212,
13,71,11,142,6,218,250,170,42,162,139,232,46,191,208,181,79,52,194,199,108,209,204,163,184,92,250,171,74,56,89,46,
155,35,112,116,85,143,8,195,230,174,194,34,222,197,190,19,173,222,91,53,164,125,43,139,44,247,13,29,151,126,163,185,
195,239,93,158,85,118,156,99,30,153,47,133,204,141,232,182,176,31,190,99,52,99,243,35,123,191,96,92,119,186,26,124,
16,125,135,119,75,121,236,107,254,247,19,5,208,164,254,8,201,240,96,120,28,109,151,238,167,62,213,135,202,21,232,251,
78,92,119,157,151,14,49,123,15,188,215,170,200,56,101,9,181,102,105,134,23,124,151,65,191,163,82,219,79,57,171,87,
93,58,45,250,255,0,67,135,140,222,211,47,192,187,98,243,56,193,241,56,107,234,210,185,231,171,240,236,14,149,178,54,
159,25,158,166,70,220,1,224,154,26,227,229,46,225,223,101,217,81,175,136,157,156,169,164,191,170,255,0,3,196,102,121,
94,79,133,82,141,12,100,170,73,94,223,194,209,77,244,185,108,231,177,199,3,117,205,185,230,18,50,52,11,109,98,177,
108,221,24,241,23,107,77,214,45,155,163,19,97,141,187,69,214,166,245,156,234,112,186,58,56,92,16,213,98,212,244,243,
151,8,222,72,113,97,177,224,79,21,198,196,206,80,167,41,71,105,222,100,216,122,88,172,109,42,21,155,209,111,93,182,
236,101,241,74,88,41,177,137,224,128,184,198,194,44,94,110,120,3,197,99,134,169,41,211,82,150,211,110,117,131,163,134,
198,212,163,69,189,21,107,95,91,216,158,211,119,0,104,108,181,36,242,99,69,191,73,104,198,187,168,250,206,215,115,17,
74,117,155,226,143,188,217,198,247,194,226,31,243,199,234,149,167,7,253,227,232,248,157,142,232,181,225,32,191,159,254,44,
208,192,36,134,155,54,208,79,81,35,99,137,178,18,231,184,216,52,105,59,149,202,198,197,207,15,56,197,93,216,233,55,
49,82,150,27,57,195,85,175,37,24,41,107,111,98,212,246,157,140,229,91,67,91,93,68,234,42,168,167,13,141,193,198,
51,123,110,184,57,85,42,148,225,53,82,54,214,143,83,187,236,195,7,141,196,97,229,132,168,166,148,100,157,184,53,157,
30,143,97,30,249,214,159,249,45,253,101,197,207,37,252,56,244,252,14,243,122,234,43,198,235,255,0,66,252,71,164,206,
49,127,242,101,80,3,155,63,88,46,179,42,127,218,98,250,125,199,185,221,237,52,242,58,201,113,199,241,35,207,228,24,
131,113,250,178,57,83,111,243,194,236,179,169,94,140,122,126,7,135,222,218,17,134,101,87,250,63,228,143,109,143,182,35,
209,166,61,35,218,11,154,216,131,77,248,93,255,0,236,186,140,187,252,76,63,124,7,187,221,196,173,149,213,79,101,159,
189,28,78,133,204,12,233,20,201,37,191,128,86,55,115,110,52,210,15,174,203,189,204,219,240,105,63,222,163,229,123,148,
164,167,94,82,142,213,163,248,227,115,179,138,183,254,7,86,226,46,4,46,250,151,157,195,255,0,123,30,148,125,195,56,
255,0,3,93,62,76,189,199,150,232,231,13,240,204,251,78,198,62,54,63,171,153,225,207,54,30,44,47,113,250,151,163,
198,183,58,78,40,248,190,229,225,10,24,248,86,146,190,181,179,159,87,196,246,21,48,62,163,13,171,99,45,113,79,35,
205,205,182,13,37,121,154,9,248,72,244,159,108,204,228,188,82,170,124,49,107,173,51,229,25,58,129,211,231,12,46,56,
154,93,33,152,0,59,118,43,216,230,51,110,132,215,49,249,199,113,184,120,83,205,112,179,124,18,248,51,234,21,99,78,
31,56,35,249,39,126,169,94,58,150,185,199,165,31,164,49,182,142,26,175,244,203,220,207,147,101,136,76,217,167,11,107,
71,141,215,179,101,236,243,9,104,208,169,208,207,204,251,146,166,167,154,97,27,224,156,125,199,212,177,86,1,130,214,127,
113,39,234,149,228,112,207,248,177,233,94,243,244,86,117,11,96,107,255,0,68,255,0,11,62,53,129,208,65,136,99,180,
148,117,65,230,39,131,112,199,105,59,52,145,191,153,123,156,101,105,82,165,41,195,106,239,63,43,238,115,45,165,152,102,
20,48,184,132,244,37,123,217,217,234,139,107,95,74,61,102,63,129,211,140,185,83,84,249,235,102,146,6,135,199,215,84,
57,225,164,144,56,30,229,211,96,177,146,240,241,130,73,39,182,201,35,233,91,167,220,229,5,149,213,196,206,117,37,42,
106,241,210,156,164,147,109,45,143,152,227,97,82,69,22,80,196,162,146,223,124,145,129,160,246,128,185,184,152,202,88,154,
109,112,38,121,124,150,173,42,89,46,46,157,79,173,40,219,164,224,204,209,103,30,193,117,217,65,158,51,17,20,174,205,
218,188,15,18,160,193,162,196,106,32,107,41,228,211,165,194,70,184,157,66,227,97,186,227,210,198,82,171,85,210,139,214,
185,184,142,219,29,185,220,126,7,3,12,117,120,37,78,86,179,210,79,233,43,173,75,94,195,22,95,13,118,105,160,107,
218,215,180,204,46,215,11,131,177,228,179,199,106,195,205,174,35,141,185,116,165,155,225,163,36,154,211,90,158,181,177,240,
30,230,190,154,23,224,117,206,20,208,2,218,119,144,122,166,237,183,145,121,250,53,36,170,193,93,237,92,44,250,254,101,
131,165,60,191,17,37,78,58,169,203,234,199,139,160,242,217,42,23,12,237,69,113,248,50,127,229,185,118,249,180,191,178,
207,213,239,71,206,247,188,160,214,125,135,191,20,255,0,4,143,109,141,67,167,39,98,100,127,80,71,210,23,67,132,157,
241,52,250,79,173,110,135,15,163,146,98,255,0,163,226,143,19,149,225,190,99,109,135,8,37,63,229,93,254,99,47,224,
122,215,188,249,38,227,104,95,52,86,224,133,79,194,117,113,216,8,203,21,166,215,241,91,250,225,112,240,115,189,120,126,
248,25,232,247,73,134,113,202,177,15,153,126,36,121,156,15,1,172,199,106,37,130,145,240,199,213,71,214,61,211,58,192,
14,0,121,202,237,113,120,200,97,98,165,52,221,245,106,62,127,185,253,206,226,179,170,179,163,134,105,104,171,183,39,101,
205,214,201,192,99,17,102,136,162,144,13,77,235,26,119,190,225,165,76,108,175,135,109,115,123,204,247,51,73,83,205,225,
78,123,86,154,126,168,179,167,153,156,6,9,24,111,245,227,245,74,226,101,235,248,175,163,226,122,13,215,205,44,4,18,
229,175,194,207,53,73,75,53,125,107,41,96,211,173,247,182,163,97,176,191,31,50,237,106,212,141,40,185,203,97,224,112,
56,42,184,250,241,195,209,182,147,190,221,75,82,185,142,166,158,74,106,169,32,151,78,182,27,29,38,225,101,9,169,197,
73,108,102,140,86,26,120,106,178,163,83,108,93,181,24,86,103,28,33,44,18,224,219,134,54,28,50,103,186,16,231,95,
103,155,220,112,90,167,39,225,18,185,217,97,233,69,225,42,77,194,239,143,139,97,168,66,222,117,109,4,2,221,170,1,
205,10,20,41,219,195,219,60,52,14,104,100,78,19,13,64,151,145,109,173,216,184,53,220,101,62,131,213,229,112,173,71,
12,210,73,169,235,219,107,106,183,17,200,150,39,83,212,58,23,216,185,166,198,220,23,54,50,82,90,72,243,85,232,74,
133,71,74,91,81,75,42,107,177,40,44,72,27,41,115,52,142,205,13,43,37,202,117,211,23,57,165,143,14,227,182,214,
183,214,87,6,181,71,28,68,34,122,156,187,5,10,185,54,34,171,118,105,167,213,107,123,217,135,2,104,57,154,138,255,
0,214,126,194,182,99,31,240,39,208,113,119,55,20,243,92,63,245,124,25,222,204,100,51,46,27,115,153,159,83,151,93,
128,187,175,234,127,3,217,110,177,168,101,111,250,227,238,145,146,106,41,126,14,159,23,93,126,166,54,202,110,222,34,247,
183,210,176,141,85,227,170,86,218,236,111,175,151,212,249,49,42,90,127,65,41,108,224,189,237,219,180,212,201,140,115,234,
171,155,255,0,41,183,249,203,126,106,210,140,31,59,247,29,102,247,240,114,173,136,143,242,199,241,29,236,217,78,89,147,
34,36,17,251,177,159,170,229,215,101,147,190,37,255,0,75,247,163,217,110,227,12,227,146,65,191,75,31,195,34,253,31,
64,230,83,226,46,115,72,187,162,31,172,177,206,230,155,130,92,255,0,3,118,245,216,105,66,158,42,82,91,92,63,228,
118,243,212,159,252,143,12,2,214,53,173,113,237,218,55,123,87,19,38,254,254,79,155,226,119,91,229,198,249,125,31,235,
248,51,206,100,168,220,230,98,96,11,139,197,254,165,216,102,238,222,15,215,240,60,198,247,148,229,56,226,210,92,143,249,
23,206,240,134,225,20,87,28,106,29,250,139,28,162,87,169,62,143,137,183,124,92,58,142,11,15,253,111,240,156,204,150,
248,225,204,19,23,200,200,193,165,112,187,220,27,127,24,118,174,86,108,156,168,171,46,20,121,253,239,170,83,163,153,84,
115,146,141,233,201,107,105,112,174,51,151,153,64,251,174,172,44,45,45,187,119,105,4,124,81,216,185,152,15,240,208,191,
239,89,231,183,93,111,44,226,28,26,181,214,205,159,69,113,29,140,111,12,138,147,32,97,53,173,47,235,165,35,172,185,
216,221,164,141,185,46,14,19,16,234,99,42,193,236,91,15,77,186,44,162,158,19,115,184,44,84,111,167,54,180,181,234,
214,155,90,184,44,100,200,229,198,42,241,111,229,35,250,138,199,56,74,240,232,103,35,123,153,73,195,19,253,80,247,51,
165,158,161,104,165,194,182,222,210,143,213,92,92,158,94,117,79,87,196,239,183,201,161,21,71,5,125,190,127,252,78,247,
71,116,162,44,165,81,35,154,44,234,167,22,249,154,213,194,206,231,165,89,116,124,89,233,55,177,165,224,114,201,174,58,
141,253,216,155,61,41,181,141,203,249,82,79,189,183,84,53,55,32,88,237,55,53,202,201,151,155,47,223,25,231,55,197,
159,246,200,166,245,46,232,153,178,109,93,35,250,57,109,36,109,180,130,185,242,106,210,56,104,3,143,151,146,225,102,201,
170,218,248,143,83,189,252,84,176,30,18,31,70,237,122,238,153,203,233,22,162,157,216,86,9,76,216,200,124,111,168,115,
156,93,179,181,6,91,110,86,178,229,100,175,205,154,92,199,73,190,93,43,85,195,206,79,83,189,151,66,253,76,249,33,
205,57,101,214,229,80,255,0,216,184,121,186,126,29,116,35,208,239,116,211,202,229,110,92,190,4,116,155,95,215,225,121,
126,155,96,41,217,52,109,243,188,187,253,75,149,146,221,185,243,37,241,60,254,249,52,227,77,209,111,108,165,39,213,24,
175,129,183,144,235,165,57,2,179,14,214,116,28,64,74,89,222,34,176,63,230,43,86,112,237,82,43,155,188,236,247,183,
164,167,66,173,86,181,166,227,214,162,205,44,238,75,112,58,114,63,24,31,170,229,142,81,174,172,186,62,40,230,111,139,
120,96,41,53,203,255,0,140,142,167,71,56,147,27,148,113,218,7,55,199,158,74,98,15,96,97,121,63,88,91,51,109,
86,92,103,85,184,40,186,213,37,83,145,255,0,37,250,24,115,157,115,105,242,108,177,22,146,95,81,21,183,181,190,55,
181,113,242,136,233,86,183,51,59,205,240,106,248,12,183,194,127,52,87,89,163,209,141,101,53,53,86,54,103,133,178,245,
212,6,22,135,114,113,112,179,188,160,139,174,118,110,237,24,223,159,220,121,45,192,209,117,177,21,28,29,154,209,126,164,
221,215,172,203,156,90,62,229,38,39,250,216,237,243,151,15,43,151,246,133,208,253,199,171,221,236,45,147,203,250,161,248,
142,54,76,165,100,181,245,70,104,26,240,218,125,67,91,111,248,64,21,205,205,106,53,8,232,190,31,129,229,119,9,135,
132,177,53,60,52,19,90,26,174,147,225,92,103,176,158,154,33,70,249,122,182,1,20,110,45,176,3,78,199,130,232,225,
57,57,90,251,89,245,44,78,30,146,162,231,162,150,140,93,181,108,212,246,31,34,134,158,89,101,142,40,88,233,36,121,
1,173,28,73,94,210,85,20,83,148,157,146,63,51,80,194,212,171,56,210,164,180,165,45,73,45,173,158,146,186,42,170,
172,157,73,135,55,15,169,235,96,13,47,37,160,1,164,27,239,117,213,209,148,33,137,149,87,37,103,241,61,238,99,71,
17,138,201,40,96,99,66,122,84,237,125,74,222,109,239,194,121,110,171,96,109,183,37,219,233,31,59,116,53,92,205,224,
242,195,20,19,184,180,178,93,90,108,119,26,77,141,214,26,106,77,197,109,95,19,147,226,181,40,194,157,105,91,70,119,
183,54,139,179,191,239,97,251,143,220,87,149,250,236,181,153,51,108,24,116,14,46,124,88,93,45,104,132,182,107,129,214,
77,103,95,247,191,222,129,176,227,205,114,176,84,154,78,77,109,58,45,211,227,97,82,84,232,83,123,53,179,239,177,77,
83,81,154,42,176,234,54,245,130,7,245,34,86,202,217,35,157,214,14,115,131,154,78,144,210,116,144,124,96,111,178,230,
30,85,165,107,159,30,204,189,5,103,30,149,114,197,78,102,204,212,114,208,215,69,83,82,41,41,112,218,99,72,249,104,
111,102,181,241,186,238,145,238,0,185,174,147,198,241,173,164,2,18,204,142,220,103,205,102,247,48,102,170,126,139,160,129,
248,102,38,252,117,172,116,164,212,52,150,69,76,198,147,21,46,225,163,172,28,136,219,81,55,224,178,185,129,230,176,10,
124,83,162,124,181,153,179,14,49,129,214,224,120,134,23,133,77,89,135,186,86,193,215,207,53,84,126,0,216,165,115,94,
93,162,242,153,116,143,138,99,185,237,84,90,251,15,201,245,76,141,144,6,131,191,11,246,217,8,209,245,63,115,100,249,
87,10,233,210,143,51,102,172,199,131,224,176,96,180,210,215,210,203,139,23,152,100,172,13,211,3,75,99,105,115,128,123,
131,200,28,152,119,84,135,235,236,115,221,25,208,152,109,4,85,29,36,67,137,207,78,226,100,169,166,194,234,230,116,151,
3,80,115,131,88,116,184,139,185,128,217,214,104,55,1,75,22,231,195,115,247,72,29,8,230,76,87,51,230,44,83,52,
230,28,201,141,84,181,167,0,137,184,68,177,82,225,129,174,212,232,158,217,38,104,115,94,0,109,192,26,110,93,98,82,
194,231,15,40,116,173,208,142,26,48,252,111,52,229,124,217,91,141,211,79,21,83,104,169,25,78,41,41,228,134,77,81,
117,114,61,250,207,6,234,37,187,218,221,232,46,122,12,241,238,166,203,24,231,71,89,195,47,229,108,169,143,97,216,142,
102,167,48,84,98,24,142,33,20,224,25,37,15,168,125,154,205,64,200,208,89,164,56,49,160,236,21,26,217,249,82,164,
141,118,10,6,97,1,80,129,64,200,66,4,4,222,200,14,206,94,204,249,131,43,98,82,87,229,204,102,191,9,170,146,
23,83,190,162,134,119,67,33,141,214,37,186,154,65,177,176,244,44,89,156,54,235,55,107,51,230,116,175,3,195,51,110,
63,83,107,216,75,136,204,251,95,143,23,44,82,55,206,122,142,44,114,226,120,132,141,164,141,213,85,78,36,150,194,11,
164,191,51,226,239,229,89,74,74,42,237,154,233,81,169,90,106,157,56,182,223,2,214,251,10,24,42,67,250,179,77,32,
119,13,38,51,245,89,69,52,245,166,101,83,15,82,155,209,148,90,125,12,222,166,202,249,154,177,195,193,50,246,39,49,
34,255,0,123,164,144,237,232,88,202,189,56,253,41,46,179,109,60,187,21,81,218,157,41,62,136,190,227,126,44,131,156,
165,105,35,46,215,55,251,198,134,126,177,11,143,44,195,13,29,181,17,219,80,220,158,115,95,251,188,44,223,251,95,196,
28,135,155,139,180,187,8,149,191,157,35,7,250,150,167,155,97,23,249,136,236,33,189,254,232,39,179,9,47,93,151,196,
200,58,58,205,133,183,24,123,72,238,153,158,213,135,150,176,156,190,198,114,190,108,247,67,111,240,255,0,122,61,230,41,
178,30,101,166,140,190,122,72,162,104,230,250,134,55,235,42,195,56,194,205,218,50,191,169,154,235,111,117,158,208,142,157,
106,74,43,158,112,94,246,105,55,44,226,78,147,67,95,68,95,98,67,5,100,68,155,111,176,212,183,60,194,146,215,174,
223,210,251,142,189,110,71,30,222,138,116,239,197,225,105,223,86,189,75,72,212,150,153,145,209,211,144,253,117,19,155,136,
153,189,155,192,94,220,201,190,221,158,85,190,53,28,165,37,107,37,194,117,85,112,49,167,70,148,148,175,82,123,34,181,
217,108,87,183,11,119,178,226,215,194,106,190,55,197,51,163,149,142,99,218,108,230,184,88,131,216,182,169,41,43,173,135,
2,165,41,210,155,167,81,90,75,83,79,106,96,112,66,162,202,88,206,226,253,234,88,92,2,92,224,214,130,73,216,0,
173,133,239,169,27,206,192,241,102,212,98,16,248,12,133,216,115,117,213,233,177,16,141,65,190,49,225,241,156,5,187,86,
181,90,22,139,191,210,217,206,114,39,129,196,66,117,41,184,107,167,244,185,184,53,250,245,30,202,183,5,155,41,116,89,
41,169,140,179,16,196,222,200,228,105,27,198,222,58,61,3,126,243,220,186,56,226,22,51,30,146,250,48,187,233,124,103,
212,235,229,50,220,230,228,234,78,162,254,62,41,198,47,141,71,110,143,82,215,206,249,143,158,22,147,186,244,71,199,31,
57,80,13,236,168,72,250,94,89,232,170,108,107,42,154,188,66,174,155,12,158,160,9,105,37,158,91,248,182,59,61,131,
112,29,177,191,16,44,120,46,135,23,156,42,21,212,35,173,45,191,161,245,60,131,123,186,153,158,83,44,69,68,227,86,
77,58,111,91,78,58,239,164,184,19,224,123,76,88,127,69,21,114,225,117,110,196,113,88,40,107,163,152,199,12,26,58,
214,72,208,62,63,88,211,176,38,192,88,30,100,165,108,254,132,37,21,13,105,237,230,25,118,244,185,182,38,157,73,215,
106,156,151,209,79,94,151,173,108,95,187,28,252,71,162,220,211,75,79,12,212,112,193,138,54,77,33,194,134,77,110,137,
199,240,92,210,1,229,196,2,59,215,42,134,113,134,171,245,173,211,168,233,51,61,238,243,204,4,146,149,29,52,248,99,
172,241,211,211,212,82,84,190,154,166,25,33,154,51,165,241,200,210,215,52,246,16,87,99,25,41,45,40,187,163,199,85,
161,82,132,221,42,177,113,146,218,158,166,138,89,83,93,138,149,76,24,84,135,161,201,249,112,230,28,192,216,37,46,109,
36,35,173,169,123,126,77,237,164,119,147,183,167,177,117,249,150,53,97,104,185,173,175,103,73,235,183,23,185,167,159,102,
49,195,203,85,53,231,77,255,0,42,224,233,123,59,79,173,96,120,44,56,110,35,136,226,82,50,63,11,171,115,163,101,
133,196,48,124,86,198,59,139,64,191,152,47,31,140,199,202,164,33,74,63,69,118,190,22,126,136,200,55,33,79,9,138,
196,102,24,136,167,82,163,106,43,106,141,53,170,49,94,164,175,205,100,99,204,239,169,131,42,214,138,109,34,73,89,212,
178,238,107,0,213,181,247,176,225,117,142,94,163,60,68,92,246,45,124,123,14,70,235,165,91,11,147,87,167,133,73,57,
45,5,173,69,45,45,79,109,150,203,158,61,153,15,192,242,223,131,85,99,184,77,13,117,75,131,229,53,51,150,129,8,
23,13,104,181,201,213,185,35,176,5,223,199,54,85,171,105,70,18,113,91,44,184,127,241,176,249,37,109,192,207,45,203,
188,5,124,77,40,87,168,211,150,148,173,104,45,137,106,215,121,107,109,113,36,122,92,23,163,222,142,99,195,160,172,158,
179,22,199,223,123,187,170,145,148,148,238,183,22,236,28,242,56,239,113,230,90,113,25,245,88,77,193,83,179,231,57,249,
46,244,216,108,93,24,226,103,139,211,131,228,45,79,214,206,195,48,76,167,76,243,224,25,79,10,128,106,187,122,214,186,
160,143,60,132,223,208,186,186,153,190,46,127,94,221,7,208,112,59,221,100,56,84,191,128,164,248,229,118,109,75,81,86,
218,87,193,77,35,105,216,239,192,129,141,137,183,228,72,104,23,178,226,186,242,155,189,70,217,223,71,41,161,134,131,142,
18,156,96,248,26,73,123,141,74,104,69,61,51,32,105,37,172,109,129,113,185,62,85,133,73,233,201,200,228,225,48,254,
45,74,52,98,238,146,245,254,217,152,182,227,96,22,187,156,135,18,132,144,178,72,193,234,41,168,149,149,141,110,87,46,
222,10,54,103,18,181,117,144,80,83,25,39,145,173,3,240,117,52,31,164,133,105,82,149,89,90,63,19,28,110,58,134,
6,151,132,170,210,230,188,83,237,104,249,198,96,207,116,149,21,111,134,12,6,138,126,172,150,182,106,176,36,55,238,3,
111,164,175,81,129,201,231,8,169,74,163,87,224,90,143,132,110,167,124,140,62,38,180,169,81,193,66,122,55,74,85,18,
151,82,90,187,93,207,56,236,203,136,187,104,98,160,167,223,249,42,72,199,214,10,236,214,2,146,250,77,190,153,51,195,
75,117,216,233,106,165,26,112,254,154,80,94,248,179,28,248,150,35,87,25,142,162,174,87,176,241,102,193,167,204,2,202,
20,41,83,119,140,117,154,49,25,182,59,23,29,10,213,91,139,224,212,151,82,73,26,237,141,206,55,183,165,108,109,35,
133,26,82,150,179,56,141,205,0,145,183,5,134,146,103,49,82,148,82,108,232,224,209,255,0,198,105,205,137,58,141,173,
228,43,139,138,127,194,145,222,228,20,191,183,82,124,255,0,6,101,198,226,44,198,222,243,193,237,107,173,123,242,183,236,
88,96,229,122,73,113,27,247,69,65,195,31,41,191,172,147,236,183,192,218,203,204,124,198,177,172,32,16,198,110,127,56,
173,88,230,163,162,223,63,184,236,119,45,78,85,157,120,195,86,168,251,217,214,204,216,105,139,46,210,214,177,238,187,165,
1,205,35,158,147,184,92,44,190,190,149,105,65,241,124,79,75,187,12,165,210,203,40,226,162,246,201,93,127,181,153,50,
4,101,216,133,113,45,7,239,77,27,143,237,44,115,183,230,67,165,251,141,219,216,83,111,21,136,109,125,88,254,35,208,
231,10,86,253,201,61,197,141,31,126,143,123,14,213,214,229,115,126,48,186,25,237,183,121,134,131,202,37,169,125,40,123,
205,94,142,233,99,53,216,129,115,244,129,77,168,30,210,46,64,250,23,43,56,122,81,138,124,254,227,207,111,119,77,210,
175,90,81,87,213,21,214,206,214,107,158,22,100,140,65,146,70,92,231,8,195,92,13,180,158,177,191,177,112,114,181,253,
162,62,191,113,235,183,121,59,100,245,93,245,94,55,246,145,231,242,35,216,49,90,237,236,95,75,97,235,26,127,98,231,
230,247,240,81,233,248,30,51,123,232,169,102,51,146,228,191,121,233,179,53,72,135,163,220,90,29,45,61,99,88,110,121,
89,223,238,186,188,181,95,19,14,147,220,238,222,41,100,245,234,113,71,222,209,227,50,5,73,131,54,2,194,65,52,242,
112,242,89,119,185,178,254,5,249,207,151,239,127,52,243,69,79,142,47,178,199,182,199,36,44,203,21,231,254,67,207,208,
188,254,13,94,188,23,58,62,195,186,41,104,101,152,137,113,66,94,227,196,228,138,227,30,116,166,54,59,178,81,233,141,
195,246,175,69,152,67,70,132,153,241,173,199,98,29,92,218,141,55,194,253,202,231,208,221,84,234,76,62,182,77,13,112,
125,44,177,239,202,236,34,235,205,80,149,170,37,198,125,191,53,134,150,18,163,190,196,223,82,103,135,232,182,74,118,116,
181,151,29,82,198,186,47,13,140,188,118,142,127,69,215,169,199,127,117,47,223,9,249,243,34,215,94,42,63,73,167,110,
157,22,123,154,238,171,93,72,0,104,180,128,14,86,177,94,82,154,254,34,183,25,250,27,18,255,0,178,75,75,146,253,
199,204,186,63,108,3,164,108,191,36,229,130,31,12,136,188,187,133,185,223,204,189,110,98,255,0,129,81,115,31,155,183,
59,7,227,148,37,13,183,86,233,179,62,137,137,6,75,135,214,144,208,26,232,164,179,91,222,14,193,121,58,46,213,35,
210,143,209,217,132,20,240,53,98,245,249,146,247,51,230,25,118,136,51,53,97,230,62,26,136,32,241,248,133,122,188,117,
107,225,231,127,222,179,224,59,149,203,148,51,140,43,135,27,252,44,244,217,153,165,153,59,17,191,245,67,245,130,234,114,
247,124,76,58,126,7,191,221,124,92,50,76,93,249,63,242,71,150,202,180,52,184,165,20,244,181,122,218,199,77,125,76,
54,34,205,37,119,25,149,105,208,154,156,54,219,226,124,239,113,121,110,31,52,195,213,195,226,110,147,150,212,236,213,162,
207,47,35,28,93,35,91,114,5,192,61,171,182,139,216,207,158,85,131,110,81,90,246,158,211,50,199,27,178,29,8,100,
241,57,192,198,72,18,55,128,102,252,251,215,69,128,147,88,185,221,113,240,115,159,86,221,117,40,75,115,216,117,9,166,
214,133,214,146,224,134,190,30,125,155,79,57,150,233,203,179,118,30,7,57,191,210,87,103,143,169,108,60,250,15,11,185,
44,43,121,214,21,127,55,193,158,254,174,45,57,119,18,46,27,10,87,253,75,206,82,149,235,83,233,71,218,113,180,173,
150,98,219,224,167,47,113,192,232,250,139,194,179,173,41,59,1,12,206,191,120,137,197,118,217,188,173,134,146,232,247,159,
59,220,13,39,229,138,21,109,177,75,182,45,30,179,48,192,243,147,177,82,193,179,97,223,210,23,73,129,127,218,105,244,
159,85,221,84,26,201,177,105,114,126,40,241,57,58,23,28,196,240,91,191,130,203,245,5,222,230,146,94,5,116,163,229,
59,131,163,39,153,201,53,254,92,253,200,234,102,22,150,229,106,208,90,111,165,163,252,225,112,240,46,248,136,126,248,15,
71,186,152,184,229,24,139,174,5,248,162,112,114,196,14,49,214,212,50,87,176,134,136,172,222,6,247,59,249,44,187,28,
194,122,225,22,185,207,27,184,236,43,148,113,21,227,38,157,148,117,112,222,239,95,69,181,26,24,117,19,169,51,172,116,
218,203,206,151,29,68,90,247,97,43,145,94,170,169,133,115,232,247,157,54,83,151,203,9,159,71,15,123,234,147,191,76,
91,58,89,154,32,220,10,34,127,24,31,170,87,27,47,149,234,190,143,137,222,110,194,138,142,95,6,249,127,241,103,159,
194,163,108,152,155,26,92,230,141,247,105,183,37,216,226,100,227,77,179,197,228,180,163,83,21,24,183,109,187,53,112,24,
177,72,196,120,188,177,178,250,118,226,111,201,103,135,149,233,166,206,62,113,73,67,27,56,67,102,175,113,170,246,216,216,
173,201,220,235,167,13,29,76,166,215,84,215,168,115,66,51,171,79,13,64,194,221,78,34,97,235,70,160,226,251,90,224,
114,178,225,206,81,240,154,87,216,122,60,37,10,203,8,232,168,175,63,90,119,227,183,5,142,83,154,90,226,211,196,27,
21,204,79,132,243,146,139,139,113,124,4,42,98,45,220,151,22,54,168,97,138,162,180,71,49,33,150,39,99,101,166,180,
220,99,120,157,134,89,135,167,136,174,161,87,101,159,49,138,165,145,197,91,44,113,146,88,215,16,46,110,179,166,220,162,
155,52,226,233,194,149,121,194,27,19,59,180,150,240,10,127,238,199,214,87,95,87,233,200,246,24,31,240,244,186,23,196,
227,215,143,248,164,246,55,241,202,230,209,254,237,30,91,51,95,218,234,116,157,168,32,135,238,26,87,186,146,19,47,140,
68,198,48,94,44,225,205,112,103,57,120,218,90,78,218,181,112,30,175,11,135,163,242,126,115,116,162,229,173,233,89,105,
109,92,59,79,58,77,138,236,145,226,30,163,126,174,41,233,240,154,120,230,137,209,187,81,120,14,28,65,28,87,30,148,
163,58,146,113,119,59,140,117,26,216,124,21,40,85,139,139,187,122,249,214,211,191,151,105,104,78,17,13,68,180,209,190,
87,72,224,94,237,238,46,54,183,5,215,99,234,84,240,142,41,234,177,236,247,41,130,194,60,28,43,84,166,156,220,158,
183,197,117,193,179,176,228,225,76,49,231,26,120,244,150,233,156,128,8,224,55,92,204,75,190,26,79,152,243,121,37,63,
7,157,210,133,173,105,191,137,218,204,204,213,151,219,191,242,237,250,138,224,229,238,213,189,79,224,122,205,216,83,210,203,
87,245,199,221,35,181,81,9,251,139,196,26,11,70,154,96,55,243,46,4,39,253,170,15,156,245,120,188,59,242,22,42,
43,85,169,175,129,197,201,4,55,20,174,212,47,247,150,254,178,231,230,250,233,194,220,111,220,121,61,238,218,142,47,19,
165,201,143,226,61,102,104,146,148,228,47,29,143,51,10,216,180,16,69,128,179,175,113,232,93,78,91,22,177,79,250,89,
239,247,107,81,75,37,131,226,169,30,189,127,11,152,50,68,237,117,45,112,54,217,209,159,173,92,222,15,74,30,177,189,
222,38,46,150,37,62,7,15,137,209,206,181,108,118,75,130,149,208,198,111,87,169,175,183,140,14,142,222,205,184,119,173,
89,74,106,179,183,17,204,223,6,116,229,151,193,201,93,185,89,115,89,55,115,75,34,26,113,73,94,4,86,144,62,61,
78,191,17,99,97,101,179,57,210,188,53,241,156,125,237,93,21,75,19,104,218,87,141,223,26,179,183,86,179,15,72,141,
139,222,138,23,51,99,225,14,225,195,226,172,178,54,252,36,211,226,248,156,109,245,20,60,75,15,40,242,223,225,52,114,
93,21,21,78,25,87,37,93,29,60,239,19,181,160,203,24,117,134,139,237,117,200,205,170,212,133,72,168,73,173,92,29,
39,81,189,246,95,132,196,225,43,207,19,74,51,106,105,45,36,157,150,141,248,77,108,235,71,71,77,136,81,54,150,154,
24,3,224,37,194,54,6,130,117,219,146,219,148,213,156,225,61,54,221,159,192,224,239,133,128,194,225,177,56,117,134,167,
24,41,65,222,201,47,173,110,3,187,155,176,150,195,209,253,36,126,21,35,252,17,204,0,184,11,190,251,111,217,96,87,
95,150,98,92,177,146,122,63,74,254,163,215,110,231,36,141,29,205,208,167,225,27,240,46,54,189,188,235,234,215,208,158,
171,28,236,131,19,13,53,121,35,132,177,254,169,92,156,234,79,74,29,15,222,116,187,217,80,143,130,196,182,190,180,127,
11,51,103,249,4,112,225,155,2,111,47,30,95,21,97,146,171,186,158,175,137,200,223,58,162,132,48,156,47,207,255,0,
137,213,200,85,146,203,150,37,108,143,241,91,82,224,7,103,138,213,196,206,169,168,215,86,226,248,179,191,222,207,23,42,
185,93,71,55,178,163,95,118,38,143,72,245,18,74,220,38,23,72,75,24,217,116,142,203,144,87,43,35,212,167,234,58,
45,244,146,117,48,205,112,169,118,88,219,200,174,44,203,15,36,237,225,47,183,161,171,141,156,107,174,186,23,196,239,55,
183,158,134,83,38,253,36,189,209,52,58,67,147,248,176,131,253,103,250,87,35,35,143,247,158,163,166,223,78,173,222,17,
175,231,248,27,217,18,67,247,49,32,191,10,151,253,77,92,124,229,127,29,116,35,183,222,214,173,178,169,127,220,151,185,
28,254,145,158,109,133,158,249,63,98,228,228,75,251,207,81,210,239,173,81,255,0,99,127,215,240,58,93,29,201,171,1,
172,23,225,83,254,134,174,54,122,173,86,61,31,22,119,123,213,84,210,192,87,255,0,185,255,0,24,153,51,244,129,152,
13,41,237,169,31,168,229,134,73,27,213,151,71,197,28,173,243,170,232,101,244,127,238,47,195,35,87,163,218,155,201,136,
139,240,17,237,233,91,243,168,217,67,214,117,91,216,214,85,37,138,87,217,161,241,55,51,233,7,41,92,158,53,17,254,
213,199,201,127,196,122,153,221,111,152,215,145,181,242,225,241,56,221,31,60,251,231,90,210,235,253,229,191,172,185,249,218,
254,28,95,63,192,242,91,216,77,248,221,117,127,170,191,17,232,115,160,182,79,149,247,223,173,143,245,130,235,50,159,241,
43,161,251,143,111,190,3,255,0,209,102,255,0,154,31,137,28,156,139,83,43,107,43,98,99,200,107,233,180,184,118,141,
96,254,197,206,205,226,180,34,249,254,7,147,222,249,248,76,77,68,248,35,126,212,143,71,139,85,26,108,2,182,78,58,
96,121,183,153,117,56,106,122,117,96,185,209,244,60,239,25,226,217,118,34,167,20,37,238,62,123,128,93,217,154,128,1,
127,190,125,77,43,210,227,117,80,159,71,196,248,150,230,47,44,215,12,191,155,221,22,123,9,89,106,42,135,14,81,63,
245,74,233,34,252,232,244,175,121,245,10,208,181,10,173,114,101,248,89,243,232,200,234,219,123,240,23,94,149,237,62,37,
77,249,138,252,199,111,21,107,189,237,135,65,58,25,109,45,61,132,108,184,24,105,90,163,190,214,122,204,242,147,120,74,
122,63,70,54,178,245,106,61,214,82,233,223,165,44,11,35,208,228,44,183,152,227,194,112,170,97,41,138,158,154,146,16,
106,28,247,23,184,202,231,52,151,184,223,107,237,176,11,181,120,167,78,60,200,240,80,200,225,140,172,245,189,57,108,238,
245,150,111,186,39,166,74,10,111,123,105,186,66,197,232,169,193,58,96,162,17,83,53,164,155,155,8,216,208,55,36,155,
46,93,57,185,43,220,232,49,56,88,80,155,131,142,190,115,214,96,254,234,14,146,40,176,150,211,215,103,60,94,174,105,
46,12,213,53,69,238,2,220,148,146,109,237,44,37,74,17,250,11,168,248,118,117,206,184,134,103,197,101,168,196,177,74,
170,162,73,54,154,119,201,196,247,146,182,198,54,58,250,213,20,153,226,122,241,21,64,150,2,26,225,125,199,126,197,108,
56,183,73,234,48,207,47,88,240,70,194,220,59,17,24,73,221,148,4,180,221,164,131,220,169,12,222,17,112,53,92,148,
41,94,188,223,100,23,33,211,56,161,46,84,200,226,133,185,82,75,205,220,110,80,133,180,155,112,88,220,216,162,204,144,
83,79,85,56,134,154,25,38,144,240,100,109,46,119,160,110,151,177,44,219,178,59,144,228,44,229,81,19,101,143,44,226,
98,55,13,77,124,144,24,218,71,104,46,178,227,212,198,80,167,244,230,151,172,237,240,123,158,204,177,191,225,176,242,151,
66,103,90,14,138,179,52,144,181,245,50,225,148,119,23,180,213,97,206,29,196,48,56,131,229,92,73,231,88,72,253,107,
244,35,210,225,183,178,207,235,237,163,163,253,82,75,188,235,82,116,75,78,73,247,195,50,198,208,7,10,106,71,72,73,
236,187,139,87,18,123,161,162,190,140,91,61,6,31,121,236,198,86,240,213,225,30,183,240,59,180,253,26,228,90,86,48,
212,79,142,215,60,88,184,117,145,83,181,221,219,53,196,122,87,22,123,162,147,250,16,59,202,27,205,210,142,186,248,150,
250,34,151,189,157,9,112,92,143,79,28,84,120,110,66,166,123,220,237,82,86,86,86,77,59,152,209,202,218,154,221,205,
185,114,92,105,230,248,138,145,111,75,71,160,236,176,251,218,101,120,124,68,32,233,202,162,119,187,111,82,182,205,156,45,
240,29,17,85,37,53,16,162,161,101,45,12,36,91,170,164,133,145,92,14,87,104,185,30,117,214,203,17,82,163,110,109,
179,221,97,242,108,22,7,70,24,106,113,135,66,214,69,45,85,85,59,220,248,42,165,97,119,198,44,113,23,242,217,106,
148,153,217,211,163,9,107,105,62,166,109,191,17,173,152,90,90,202,137,63,62,66,127,106,212,238,246,156,216,198,17,250,
42,198,179,174,227,114,125,40,157,139,45,123,73,0,13,198,222,69,27,185,116,108,104,213,81,138,150,117,114,86,226,1,
183,191,222,234,11,62,160,185,20,234,232,59,168,174,171,157,86,47,45,142,38,62,14,165,90,137,115,77,175,114,60,86,
37,209,213,77,109,107,231,102,47,27,88,79,138,39,235,36,112,29,238,60,74,239,168,103,176,167,13,23,13,124,214,71,
201,243,109,234,113,24,204,68,170,195,20,148,94,205,45,57,63,91,123,89,232,48,28,163,131,96,248,83,169,234,27,29,
85,68,191,191,76,91,107,143,146,222,96,91,210,186,236,102,105,91,17,83,74,58,146,216,143,97,185,221,194,101,185,62,
17,210,172,149,74,146,250,82,183,7,18,225,75,143,133,240,155,206,194,114,245,45,91,241,40,48,166,154,150,199,165,175,
6,193,160,11,6,180,14,7,149,248,173,43,23,136,156,85,41,79,85,255,0,119,238,57,255,0,39,114,188,54,33,227,
225,65,105,168,217,91,85,172,172,146,92,15,130,251,79,152,226,89,74,178,145,149,56,166,39,52,20,116,183,46,28,92,
231,56,238,24,214,243,61,252,23,169,195,230,116,234,56,210,164,156,165,240,227,108,248,86,111,184,124,94,17,85,204,51,
9,198,149,45,171,133,185,61,106,17,143,11,224,109,187,45,183,118,60,181,215,108,124,246,229,187,208,205,50,16,135,191,
232,183,0,130,183,31,126,96,196,35,18,81,225,110,108,140,137,220,38,156,239,27,79,246,69,139,143,112,3,154,234,179,
108,90,161,71,69,109,151,237,158,247,123,237,205,203,55,204,60,44,190,133,45,127,238,250,171,226,125,19,1,163,139,3,
193,167,166,6,57,234,42,229,53,21,147,189,129,221,116,151,184,54,60,154,126,47,125,207,21,229,177,120,249,215,168,165,
29,73,43,35,238,155,159,220,110,23,45,195,74,24,132,170,84,156,180,164,248,221,238,151,66,253,78,126,107,170,107,48,
9,106,29,8,154,168,3,13,48,118,231,172,147,197,219,190,215,250,83,46,131,157,101,27,218,59,95,66,214,103,187,58,
244,176,249,116,235,120,53,42,186,225,77,127,52,252,221,75,142,199,202,51,14,18,204,6,42,60,57,237,107,171,29,31,
95,60,128,222,196,155,6,14,225,110,60,201,94,191,3,137,120,167,42,171,232,222,201,124,79,206,219,168,200,225,145,211,
161,129,154,78,179,142,156,223,21,221,148,87,50,75,91,225,111,137,33,147,240,19,152,179,68,52,146,92,83,198,58,250,
135,118,70,222,35,202,77,154,60,171,60,126,43,197,104,202,167,15,7,73,195,220,150,68,243,188,206,150,15,234,183,121,
62,40,173,189,222,179,238,142,148,151,236,208,7,0,7,0,57,1,220,190,123,38,228,238,246,159,177,169,66,52,160,169,
193,89,45,75,160,130,210,227,117,141,236,108,122,192,26,77,239,191,106,92,36,124,199,165,42,18,49,58,60,84,2,122,
214,24,94,226,111,187,120,125,7,232,94,183,115,213,244,161,42,79,131,95,89,249,251,126,60,169,82,197,80,204,32,181,
77,56,190,152,235,93,143,176,249,242,244,103,197,138,148,49,96,0,78,252,21,37,143,191,101,156,10,12,187,146,168,104,
186,173,53,245,44,21,117,174,60,67,220,46,200,255,0,65,132,126,147,156,188,54,117,139,240,213,244,99,178,58,189,124,
39,234,61,235,247,63,44,187,42,241,138,171,207,173,231,116,71,129,124,125,102,248,4,21,212,222,231,210,45,99,28,173,
235,230,140,72,198,57,145,157,99,91,65,241,185,29,248,89,101,23,160,157,182,179,141,94,138,196,78,42,105,56,199,94,
180,158,190,7,175,101,143,140,102,12,194,49,12,240,252,72,195,29,69,60,47,12,142,41,126,43,216,211,192,249,119,62,
117,238,176,56,47,3,133,84,175,102,246,181,198,251,143,202,155,168,221,42,204,115,233,99,156,20,233,193,165,21,45,142,
49,227,254,173,111,214,125,123,6,168,158,183,5,134,170,122,67,72,100,110,166,192,95,171,75,121,114,22,219,146,241,120,
186,113,165,85,194,50,210,183,9,250,111,115,184,186,184,204,190,158,34,173,47,5,164,174,163,123,217,112,112,43,106,224,
182,164,109,185,164,21,161,51,182,146,26,74,92,197,196,141,36,158,5,91,147,69,189,133,37,150,58,118,234,154,70,70,
222,101,238,13,31,74,177,139,158,168,171,154,171,86,167,65,105,85,146,138,231,105,123,206,109,78,99,203,244,224,245,248,
205,24,32,95,75,95,168,250,5,215,46,158,3,19,63,163,77,157,14,47,117,121,38,26,254,23,23,5,204,157,223,101,
206,53,71,72,25,102,17,247,185,106,170,15,252,168,109,250,214,92,216,100,152,185,109,73,116,190,227,203,226,183,208,220,
253,21,252,57,78,111,249,99,111,196,209,201,168,233,54,149,174,253,203,131,200,251,112,51,77,167,232,1,115,97,185,249,
191,167,83,169,30,107,21,191,6,25,63,236,248,70,255,0,170,118,236,72,243,149,121,190,73,222,76,88,30,15,21,255,
0,8,211,245,142,244,184,149,218,83,202,212,86,186,146,126,187,123,143,9,141,221,220,235,201,186,120,58,17,231,208,210,
125,114,111,220,113,42,171,101,173,152,62,102,196,210,5,128,138,54,198,61,0,46,117,58,81,164,173,30,214,223,188,242,
120,220,194,174,58,106,117,82,86,228,198,49,93,81,72,163,52,131,127,218,178,119,52,193,69,25,227,115,123,119,90,228,
142,109,41,163,114,54,115,90,36,206,210,149,59,153,230,102,141,0,144,110,219,172,34,239,115,151,136,167,161,162,185,142,
190,92,130,158,105,103,117,69,59,100,44,12,44,38,254,41,185,221,112,177,243,148,84,84,93,175,115,211,110,83,15,70,
180,234,186,208,82,113,209,183,54,182,111,230,42,56,5,4,21,77,132,9,29,47,86,100,222,246,210,77,188,139,141,129,
171,45,55,11,234,181,206,235,117,88,10,43,13,79,17,24,121,206,90,55,215,123,89,187,116,22,202,20,161,210,87,115,
241,99,250,202,153,165,75,40,122,204,183,9,131,83,150,35,162,30,246,122,76,209,11,91,147,233,195,218,8,19,55,143,
145,203,171,203,164,252,101,219,139,184,247,123,177,163,21,147,83,140,184,36,189,210,52,178,44,246,169,196,88,192,26,211,
28,119,22,236,113,92,156,225,121,144,191,27,58,93,238,106,69,226,49,54,86,180,99,239,103,127,57,226,20,237,232,222,
90,55,82,71,214,154,184,164,240,139,157,90,120,104,183,11,115,92,92,167,251,245,20,184,253,199,123,190,6,172,174,85,
92,245,94,42,220,23,210,90,250,79,59,145,42,11,170,107,34,14,241,68,109,54,253,37,203,206,97,104,197,243,157,14,
246,184,157,42,181,224,158,165,24,190,211,171,156,221,108,157,84,119,248,204,253,112,184,89,82,254,211,31,95,184,244,155,
224,78,217,37,103,207,31,196,143,63,144,164,115,179,5,75,111,252,220,159,243,5,217,103,81,181,24,244,252,15,19,189,
157,86,243,42,169,242,31,226,71,167,205,207,31,113,88,136,236,140,126,176,93,78,88,191,181,67,167,224,125,7,119,53,
23,144,177,95,210,191,18,60,110,67,125,243,139,91,219,4,159,80,93,238,112,191,179,122,209,242,157,238,106,95,58,138,
254,73,124,15,127,152,156,6,82,196,191,236,239,250,151,157,192,255,0,136,135,74,62,207,186,151,108,163,20,255,0,233,
203,220,124,223,41,73,255,0,206,212,0,27,92,188,127,144,175,77,153,71,251,44,253,94,243,225,187,136,170,158,123,133,
92,242,252,44,250,110,33,47,252,30,172,127,201,127,234,149,229,40,71,248,145,233,94,243,244,6,105,85,44,21,111,232,
151,225,103,203,242,149,67,155,155,112,210,28,90,68,151,4,31,236,149,235,179,24,219,15,55,251,218,126,118,220,101,109,
44,223,11,23,178,255,0,6,125,62,165,247,195,167,60,250,167,254,169,94,74,146,180,215,74,63,67,227,101,165,133,171,
253,50,247,51,229,249,76,150,230,140,48,135,127,42,223,213,43,214,230,63,220,84,232,63,60,110,53,127,234,152,79,234,
94,230,125,63,16,120,110,13,88,65,225,3,255,0,84,175,37,65,94,172,122,87,188,253,9,153,212,209,192,215,127,201,
47,194,207,154,229,106,199,28,209,65,19,157,112,95,125,251,116,21,234,179,26,75,192,77,254,246,159,5,220,110,62,94,
85,195,83,110,250,255,0,226,207,93,155,11,95,147,49,18,45,126,168,19,243,130,233,114,203,172,84,58,79,166,110,218,
81,158,71,138,107,110,143,197,30,119,38,97,205,168,193,103,155,194,103,129,222,16,89,170,34,47,109,3,180,119,174,211,
54,175,161,85,70,201,234,225,233,60,62,247,249,82,196,96,106,85,240,146,131,211,106,241,183,37,113,167,198,113,106,232,
105,240,236,225,239,116,122,165,133,147,198,223,190,110,92,13,137,7,210,185,212,171,74,182,27,194,189,78,204,242,152,236,
186,134,93,157,120,140,47,40,70,112,90,248,83,179,119,235,62,131,83,135,225,194,138,174,216,125,32,180,50,17,247,150,
237,102,158,229,230,169,215,171,167,31,61,237,92,60,231,219,177,121,94,2,56,122,246,195,193,90,51,183,154,184,34,249,
143,1,148,116,187,57,225,160,139,141,110,63,253,183,47,71,153,234,194,212,253,240,163,226,155,135,180,179,204,34,124,111,
240,72,247,216,152,99,114,230,35,113,226,248,51,246,243,47,57,134,191,135,135,74,62,209,156,70,49,202,241,87,217,224,
229,238,60,199,71,248,145,165,205,112,8,70,130,232,101,101,239,219,27,129,250,23,117,155,65,248,9,59,241,123,207,152,
238,3,17,78,121,157,42,58,54,77,73,245,69,191,129,234,51,28,224,101,44,79,79,56,127,212,23,77,129,139,241,152,
116,159,78,221,93,116,178,108,93,185,63,20,121,156,145,136,117,56,196,241,150,176,151,210,72,208,92,46,121,46,227,53,
167,252,36,215,26,62,115,184,44,92,94,54,80,151,34,79,170,198,254,100,150,19,149,43,139,155,190,150,219,127,237,181,
112,240,17,151,140,66,223,189,76,244,91,172,173,73,228,248,157,37,174,203,241,68,228,101,42,120,228,194,171,222,101,33,
189,116,96,0,63,178,87,55,51,155,141,72,43,112,51,204,238,31,11,78,166,19,19,39,45,90,80,247,51,82,72,4,
29,38,65,27,95,172,24,174,13,173,248,5,110,140,244,176,45,190,63,137,214,85,195,170,27,171,167,4,239,120,255,0,
197,152,243,96,119,188,144,143,250,143,244,149,150,91,253,235,232,248,154,119,108,159,136,83,95,207,255,0,22,106,224,120,
125,60,185,125,210,204,206,179,92,196,22,187,128,210,54,183,164,173,216,202,242,141,109,24,234,178,247,157,118,230,242,170,
21,114,231,86,172,116,180,166,214,190,13,21,193,214,115,171,227,167,167,204,34,24,98,13,101,217,226,141,247,54,186,228,
209,148,167,71,74,79,94,179,163,204,233,209,195,230,74,149,40,217,94,58,186,108,97,198,99,115,49,105,201,137,241,7,
188,185,161,205,211,113,126,75,102,22,73,211,90,238,113,115,250,78,24,202,141,193,197,54,218,186,182,171,155,121,117,172,
253,208,233,32,138,77,218,62,248,192,235,113,237,90,49,205,249,169,59,109,59,45,202,198,23,170,231,5,47,163,181,39,
199,198,113,95,97,43,237,176,185,250,215,61,108,71,148,169,101,57,116,179,208,196,71,81,7,247,108,250,130,235,101,181,
250,207,109,69,175,7,79,162,62,228,121,233,13,231,121,254,209,250,215,101,21,169,30,34,171,189,73,116,179,106,162,158,
24,240,234,121,88,14,183,143,24,147,199,101,170,19,147,156,162,246,35,177,197,97,105,83,194,210,169,5,231,61,166,158,
235,113,213,157,28,57,172,48,203,169,141,119,140,56,139,242,92,106,237,221,88,239,50,152,65,194,110,73,61,107,131,152,
197,137,181,173,168,102,150,181,183,103,0,45,204,172,176,237,232,187,154,51,136,70,53,99,162,173,171,226,117,105,135,238,
10,126,95,123,31,181,113,42,125,57,116,158,139,6,191,179,210,254,149,241,57,24,159,139,140,84,91,111,27,246,46,102,
31,93,56,158,103,56,90,56,202,189,39,167,138,130,139,64,164,62,17,213,27,2,206,189,192,122,56,46,170,85,170,95,
79,85,250,17,244,26,25,102,19,69,97,188,237,7,193,167,43,117,108,60,197,61,49,169,196,25,78,199,134,151,19,103,
59,123,91,127,216,187,105,212,208,131,147,62,125,133,194,188,78,38,52,32,236,219,218,249,142,198,97,15,158,146,26,135,
200,203,106,12,208,214,219,123,113,186,224,224,90,140,156,82,61,78,234,99,58,244,97,94,82,91,82,178,92,54,219,126,
126,46,3,127,3,101,178,253,63,231,63,235,92,108,99,254,52,189,71,115,185,200,91,45,165,211,47,121,173,43,191,253,
33,192,238,246,126,162,219,21,253,138,94,191,121,192,173,47,254,165,167,46,120,254,19,115,50,59,254,10,214,143,235,153,
251,86,156,2,254,47,169,157,150,235,101,253,129,47,230,143,196,235,214,74,70,83,196,152,15,24,71,214,23,10,148,127,
180,83,124,231,167,204,43,63,35,98,227,252,159,20,112,178,123,180,215,215,59,254,83,127,93,118,25,162,243,33,210,253,
199,143,220,28,237,136,196,191,229,143,226,59,249,150,91,228,195,255,0,107,143,234,114,235,178,248,255,0,105,255,0,107,
248,30,207,117,245,175,145,255,0,249,33,238,145,175,146,101,180,120,149,184,125,235,235,114,219,155,199,93,63,95,192,225,
111,121,90,209,197,255,0,248,253,242,58,153,181,193,249,118,144,19,194,164,254,161,92,60,179,85,105,116,124,79,69,187,
134,165,150,208,191,164,255,0,139,57,217,82,110,170,12,74,198,215,116,86,244,57,114,179,40,105,58,126,191,129,209,110,
39,17,224,169,226,237,199,15,116,139,102,247,153,178,253,25,36,159,221,46,253,69,50,181,163,90,125,31,19,102,238,230,
235,101,184,118,253,35,252,38,198,74,140,183,6,172,63,245,45,253,69,175,54,119,171,30,143,137,204,222,242,150,142,10,
187,255,0,168,191,1,165,158,108,113,92,60,31,234,15,235,173,217,63,247,115,233,248,29,94,248,246,120,188,42,124,135,
248,207,81,157,128,57,44,129,253,108,127,90,234,114,159,241,94,166,125,7,124,37,124,137,175,230,129,196,200,236,62,3,
136,144,63,149,143,245,74,231,231,15,207,135,67,247,158,79,123,152,53,67,20,215,42,31,133,154,153,252,151,123,218,6,
255,0,190,255,0,165,111,201,53,120,79,87,196,235,55,206,110,94,41,111,231,255,0,137,183,145,222,232,242,205,67,123,
106,157,250,173,90,51,133,122,233,243,124,89,217,239,113,81,211,202,170,174,58,143,240,196,166,122,112,62,245,157,190,36,
188,124,161,101,147,175,239,61,70,173,242,38,159,137,190,105,251,209,187,147,100,13,202,178,11,220,248,83,255,0,85,171,
70,107,27,226,23,66,247,179,180,220,13,85,28,162,127,247,37,238,137,202,207,211,106,143,13,242,203,254,149,204,201,99,
103,83,213,241,60,230,249,149,244,163,132,255,0,127,252,77,236,141,41,25,98,67,255,0,82,251,122,26,184,217,196,127,
142,186,23,196,238,183,184,170,214,83,47,251,146,247,68,210,233,9,229,209,97,123,115,151,246,46,70,70,172,234,122,190,
39,83,190,157,70,225,131,255,0,127,192,233,244,113,37,176,26,219,159,231,35,245,2,226,103,209,254,52,58,62,39,121,
189,61,75,101,248,139,250,69,248,81,151,164,71,143,185,218,67,255,0,85,254,135,44,50,53,252,121,116,124,81,202,223,
82,162,242,101,7,255,0,83,254,50,57,253,28,184,117,216,155,187,162,253,171,149,158,173,84,253,103,71,189,76,214,158,
46,92,208,248,157,60,252,240,114,141,193,184,21,49,254,213,196,201,87,246,159,83,61,14,249,149,52,178,91,175,73,15,
137,196,200,18,1,139,86,184,157,188,29,191,174,185,249,220,127,135,5,207,240,60,150,246,21,127,182,226,37,252,139,241,
30,135,57,76,95,146,230,35,148,209,126,178,235,114,168,219,20,186,31,184,246,251,191,174,229,145,84,254,168,126,35,207,
228,106,135,123,245,84,194,120,211,94,223,164,23,99,156,65,120,40,190,127,129,226,247,184,196,191,30,173,27,255,0,151,
255,0,36,122,156,195,32,251,146,196,59,225,35,210,64,93,70,6,63,218,33,210,125,19,117,53,23,145,177,95,211,110,
182,145,227,50,219,11,179,61,21,141,252,115,250,165,119,184,247,106,19,253,240,163,229,123,146,131,150,109,135,183,27,252,
44,246,117,109,45,195,170,45,183,222,95,250,165,116,84,221,231,30,149,239,62,169,141,131,142,26,175,244,203,240,179,192,
97,240,182,108,66,146,25,91,170,55,200,214,184,95,136,94,146,188,220,97,41,45,182,103,197,178,188,60,107,98,104,82,
168,175,25,74,41,174,99,211,212,80,211,203,19,163,116,119,107,91,102,139,157,172,54,93,68,43,74,46,233,159,66,197,
101,244,42,193,194,81,212,150,173,111,85,182,30,64,77,212,72,37,105,179,155,184,244,46,243,71,73,88,249,119,134,240,
19,85,35,181,28,204,74,181,245,85,2,121,101,115,228,181,174,87,50,133,61,5,162,182,30,111,54,197,248,205,79,11,
55,121,28,211,87,37,239,114,87,41,68,232,101,89,179,3,156,92,73,43,35,75,119,35,210,169,136,28,80,34,86,38,
118,32,141,214,70,33,8,71,52,1,1,214,163,161,193,28,198,63,16,198,221,9,59,152,224,166,50,16,60,164,129,117,
195,171,90,186,213,78,157,250,93,187,207,69,129,203,242,185,40,203,25,139,113,227,81,131,151,107,113,87,235,61,46,26,
238,142,225,146,54,186,155,22,196,229,113,176,137,237,176,39,179,75,72,186,235,42,249,73,166,239,24,175,223,25,237,178,
248,238,42,155,140,84,107,87,155,224,107,107,226,180,90,185,245,60,51,16,172,167,193,224,134,130,26,140,34,6,179,75,
41,154,209,11,154,63,180,27,251,77,251,87,154,196,98,42,57,56,206,166,151,67,212,125,183,38,201,114,232,97,225,90,
134,13,81,191,4,162,180,151,78,215,175,166,252,102,71,84,205,43,175,60,175,148,246,189,197,199,233,92,54,174,122,88,
37,29,72,139,220,40,91,21,59,114,84,16,69,208,197,162,133,128,131,99,99,219,216,178,185,173,194,235,86,162,237,141,
186,64,220,216,90,229,70,221,202,168,171,36,245,216,130,214,129,102,139,14,192,151,108,170,9,43,32,26,0,67,43,18,
88,254,76,113,242,4,186,46,131,181,210,53,106,43,25,74,219,200,232,25,110,61,108,205,140,15,74,221,78,139,158,203,
250,147,103,91,139,204,97,132,87,155,138,254,169,198,62,243,200,102,28,99,195,98,234,160,204,88,102,30,70,218,160,172,
146,66,124,161,141,178,238,176,56,79,4,239,42,82,151,76,82,247,179,230,91,170,221,7,142,195,193,210,199,210,161,110,
24,213,156,159,173,66,54,238,47,147,114,253,77,206,57,95,136,58,180,59,83,41,73,115,200,35,129,147,198,223,125,192,
243,169,154,227,98,151,139,211,134,143,30,206,173,67,123,253,205,86,156,222,109,139,196,58,203,90,167,174,77,62,7,63,
59,94,189,139,87,27,226,61,152,167,96,34,204,1,116,90,108,250,194,195,197,61,72,191,84,209,200,108,166,145,155,164,
143,3,210,52,116,236,165,142,106,218,151,185,197,165,148,180,172,54,241,191,10,71,30,96,11,11,47,67,145,74,78,78,
52,215,75,230,224,72,248,238,250,212,168,66,148,42,226,234,54,218,106,157,53,171,206,250,211,147,225,73,106,75,140,249,
136,94,177,159,159,81,55,80,202,229,152,199,61,225,173,105,113,38,192,14,36,246,33,85,217,250,3,9,192,89,150,178,
253,54,9,226,153,226,26,234,156,211,112,233,220,1,127,205,217,191,162,188,22,107,138,240,248,134,214,197,169,31,173,55,
5,145,44,163,40,167,78,74,211,159,157,46,151,177,122,149,141,173,45,186,235,174,207,99,36,97,146,154,9,234,161,123,
216,28,232,157,169,151,228,226,45,127,45,137,244,173,138,164,161,22,151,9,196,171,131,163,136,171,78,117,21,220,29,215,
51,181,175,211,109,157,39,195,243,46,38,236,91,52,85,213,146,237,26,203,35,14,252,22,55,96,23,190,192,97,252,5,
8,195,135,135,164,252,143,186,236,225,230,217,181,124,87,213,189,163,205,21,169,35,234,153,19,47,59,3,202,17,85,212,
55,77,86,38,214,212,16,126,51,97,254,76,30,203,238,255,0,33,106,243,57,246,47,194,85,240,81,217,31,121,246,221,
233,119,62,176,152,9,102,53,87,159,87,103,52,87,123,215,212,122,91,130,87,66,125,109,146,54,84,162,251,168,83,206,
231,124,51,223,44,155,84,214,52,58,88,64,157,159,163,199,252,183,93,158,81,136,240,56,152,183,177,234,235,253,79,15,
190,38,81,229,60,142,180,98,175,56,121,235,253,187,126,237,207,136,222,220,23,189,63,37,95,136,20,7,174,232,235,1,
102,49,156,99,158,170,38,201,65,64,223,10,168,107,184,62,199,196,103,233,58,194,221,151,92,12,207,23,226,212,28,184,
94,164,122,173,198,100,18,206,179,74,120,118,188,197,231,75,161,119,236,62,201,36,207,158,103,203,35,139,158,247,23,56,
246,146,190,126,245,187,179,246,5,56,198,17,81,138,178,70,39,18,170,18,103,156,206,88,207,188,249,82,161,236,113,19,
206,58,136,136,228,72,220,249,133,254,133,217,229,88,95,24,196,69,61,139,91,60,54,239,243,255,0,35,228,245,37,7,
106,149,60,200,244,189,175,212,175,235,177,241,170,74,185,232,235,25,83,78,240,217,89,241,92,90,29,111,49,4,47,115,
82,156,103,23,25,108,103,229,76,46,42,174,26,180,107,81,118,148,118,106,79,177,221,31,109,202,15,197,101,203,81,214,
227,53,146,79,81,83,247,214,181,246,29,91,63,7,128,226,120,250,23,132,205,163,70,53,188,29,8,217,47,121,250,187,
123,250,185,150,35,45,88,204,206,171,156,170,107,73,219,84,118,45,137,109,219,209,99,184,230,223,129,93,106,118,61,172,
145,75,233,226,178,218,99,123,31,48,207,249,154,105,49,198,225,184,109,92,176,199,76,8,149,208,200,91,173,231,136,54,
227,110,30,91,175,89,146,101,241,84,188,45,88,221,203,101,215,7,234,126,123,223,67,118,21,167,143,88,28,5,87,24,
210,77,73,198,77,94,79,106,213,183,71,103,77,207,7,36,178,72,226,100,123,158,123,92,226,87,161,140,82,216,143,142,
212,175,82,171,188,228,219,231,109,149,185,89,88,215,118,16,132,32,8,9,8,84,88,44,76,209,145,171,22,111,129,209,
163,115,88,207,24,254,23,53,198,170,155,122,142,239,1,56,198,62,119,25,218,146,40,102,161,100,128,120,205,32,94,220,
183,92,8,202,81,155,71,173,171,70,149,108,60,106,37,173,89,123,206,214,84,167,99,231,171,102,159,192,97,250,74,224,
102,83,105,69,244,158,171,113,56,88,78,165,120,91,130,62,246,111,230,248,4,120,21,32,111,1,83,195,244,74,227,229,
115,189,89,95,139,226,119,91,186,195,120,60,190,130,143,47,254,44,197,145,226,46,150,191,98,70,152,248,249,92,179,205,
229,170,30,191,129,198,222,234,139,115,196,234,213,104,123,228,117,115,188,218,50,188,12,249,51,180,91,244,74,225,229,17,
189,119,208,122,29,240,234,170,121,85,52,185,107,220,206,94,70,152,186,167,16,32,126,4,99,252,197,115,51,136,90,48,
245,158,123,123,140,67,117,113,77,46,8,123,217,209,206,224,253,201,60,143,235,163,250,215,23,40,255,0,16,186,25,223,
111,137,127,35,73,174,92,61,231,23,32,184,183,19,175,113,63,200,55,245,215,59,58,87,167,14,151,238,60,158,246,82,
113,197,98,91,228,71,241,29,188,227,45,242,101,96,54,248,209,240,252,240,184,25,84,109,138,143,175,220,122,205,222,215,
111,34,174,159,28,127,18,60,230,66,146,217,146,166,223,138,187,245,154,187,76,234,63,192,143,79,193,158,31,123,74,182,
205,42,219,209,191,197,19,211,230,167,147,146,241,45,255,0,146,31,172,23,83,150,175,237,84,250,126,12,247,251,180,155,
121,22,47,250,87,226,71,143,200,110,182,118,136,118,195,32,250,23,117,156,175,236,175,165,31,48,222,214,86,207,161,126,
24,79,220,143,161,102,39,143,185,44,72,19,252,217,255,0,82,243,120,5,253,166,159,74,62,221,186,170,139,200,216,187,
242,37,238,62,105,148,100,7,60,97,215,249,110,253,71,47,85,153,199,251,36,253,94,244,124,15,112,213,147,207,240,189,
50,252,18,62,145,93,80,29,135,213,0,47,247,137,55,253,18,188,181,24,90,113,233,94,243,238,249,142,43,75,15,91,
250,39,248,89,243,12,170,231,59,55,225,182,63,202,127,164,175,91,153,43,97,170,116,124,79,207,155,138,155,150,117,132,
183,43,254,44,250,140,178,223,14,168,7,250,151,159,242,149,228,163,31,62,61,43,222,126,135,175,90,248,90,171,249,37,
248,89,243,60,176,242,220,209,133,90,194,243,176,125,11,213,102,10,244,42,116,51,243,254,228,42,56,230,184,43,114,227,
238,103,210,49,41,181,224,213,160,112,234,36,253,82,188,182,30,22,171,14,149,239,62,241,155,226,52,176,88,132,182,104,
79,240,179,230,153,95,87,221,70,30,226,63,12,254,161,94,175,49,183,128,154,253,237,62,9,184,221,47,43,97,101,207,
255,0,22,123,156,104,107,201,152,150,174,113,127,168,47,63,132,213,138,167,110,51,235,219,160,90,89,30,47,75,147,241,
70,190,71,137,191,115,243,109,252,232,254,168,91,115,137,63,12,186,62,39,7,123,154,43,201,213,63,238,63,194,142,14,
44,198,142,144,106,15,31,221,113,255,0,165,118,24,102,252,78,63,210,254,39,142,207,32,150,233,42,191,250,144,255,0,
137,238,49,11,248,13,109,135,242,50,254,169,94,126,135,210,135,74,247,159,93,205,127,195,226,45,200,159,225,103,206,178,
139,89,247,91,134,60,55,73,187,175,234,220,189,62,102,223,139,212,95,189,168,248,110,225,161,31,44,224,228,149,181,191,
193,35,218,226,211,7,224,24,131,71,226,210,125,75,161,194,194,213,160,249,209,245,156,243,16,167,151,98,162,189,28,189,
199,140,201,228,51,53,210,158,198,72,127,251,101,119,185,166,188,60,189,94,244,124,167,112,109,67,56,162,249,167,248,25,
235,177,169,154,252,167,137,11,241,135,246,133,211,97,33,108,69,62,147,233,123,161,196,41,228,248,181,252,159,20,121,92,
173,102,227,250,135,226,211,125,65,118,249,142,186,54,231,71,206,183,24,244,115,45,37,232,234,123,145,187,152,165,190,89,
172,23,226,27,250,225,104,192,199,248,241,245,251,142,219,117,85,111,149,87,95,211,248,145,163,148,158,91,134,87,120,223,
202,71,183,153,203,126,102,175,56,116,63,129,212,110,30,163,142,23,19,175,235,67,221,34,134,71,124,38,83,184,155,253,
226,195,230,57,101,163,253,134,93,63,20,106,117,95,202,170,77,242,63,225,34,249,145,196,224,208,127,126,63,84,169,128,
95,196,125,31,19,110,235,100,222,10,159,245,252,24,193,64,110,91,184,190,245,47,227,249,173,83,23,174,191,169,124,75,
185,228,163,149,221,112,212,151,186,39,14,174,39,207,156,25,28,54,213,169,142,23,225,176,191,236,93,133,41,40,225,155,
151,57,227,241,212,101,95,59,140,41,109,188,95,82,191,192,190,96,142,121,122,186,151,57,186,24,52,90,251,220,155,172,
112,82,140,111,5,181,155,183,81,74,181,93,26,242,107,70,58,182,235,214,238,78,17,8,109,3,234,89,44,141,123,159,
160,134,145,107,11,30,206,244,197,78,243,80,104,203,34,195,168,225,229,94,50,105,183,109,86,182,171,62,38,114,177,42,
102,82,214,245,113,151,22,150,135,120,220,119,92,186,21,28,227,118,121,204,223,9,12,45,125,8,54,211,73,235,231,58,
236,218,24,64,254,173,159,80,92,55,181,244,179,211,65,90,20,215,242,199,220,142,8,0,214,0,69,198,190,7,202,187,
6,237,19,198,69,39,93,39,199,241,58,85,49,66,216,101,211,19,5,129,181,135,5,197,167,41,93,107,59,252,93,26,
74,19,180,86,171,156,181,204,60,233,211,195,155,251,150,95,207,31,82,226,87,126,114,59,252,166,63,194,159,74,247,24,
113,95,223,225,254,239,246,149,158,27,99,233,56,185,215,247,144,254,159,139,58,84,223,197,244,251,255,0,38,62,178,184,
181,62,156,186,78,255,0,8,255,0,179,82,254,149,239,103,39,20,191,190,245,31,159,251,23,51,15,253,220,79,55,156,
255,0,141,171,210,122,136,223,106,214,131,242,130,234,100,188,195,232,52,103,106,234,252,103,157,194,1,126,59,21,191,181,
245,21,217,226,157,169,63,81,226,50,52,231,152,66,223,205,238,103,103,25,141,163,5,97,60,68,195,234,43,131,132,151,
241,95,65,234,119,65,73,44,12,91,219,164,189,204,216,194,100,13,192,41,133,248,185,255,0,172,181,226,99,122,210,245,
123,142,110,73,85,71,46,164,185,229,239,52,195,76,153,242,23,1,127,25,191,168,183,183,108,35,245,251,206,174,49,117,
55,67,77,243,175,194,111,102,54,17,132,178,251,94,102,126,213,198,192,63,226,62,134,119,27,172,167,108,28,111,202,143,
196,223,172,149,191,115,120,131,73,227,21,190,144,184,244,163,252,120,62,115,185,199,214,75,43,197,69,191,171,241,71,31,
42,188,54,166,184,158,113,176,127,153,115,179,37,120,195,165,251,143,47,184,170,138,53,177,47,249,99,248,142,190,98,115,
157,148,93,110,30,21,23,212,229,194,192,171,98,125,79,224,122,109,213,201,207,38,118,244,144,247,72,195,147,117,54,12,
68,158,216,191,212,179,205,108,220,61,127,3,137,184,5,40,195,20,223,253,63,249,29,108,203,40,118,94,167,105,223,247,
79,250,10,225,229,241,181,105,116,124,79,75,186,234,234,89,109,36,253,39,252,25,161,150,91,173,184,128,2,195,84,95,
83,151,35,48,118,208,245,252,14,155,113,241,211,88,148,182,94,30,233,27,57,162,39,12,189,71,198,222,20,239,212,90,
178,233,47,13,46,143,137,207,221,157,25,44,182,135,253,199,248,77,188,154,64,194,170,219,255,0,80,223,212,90,115,85,
252,72,190,111,137,217,238,2,73,97,43,199,249,215,224,53,243,156,34,92,107,15,23,219,168,63,174,182,229,51,209,165,
62,159,129,193,223,3,15,225,113,216,85,252,143,241,157,236,228,215,63,39,134,131,107,203,31,237,93,118,84,210,196,223,
153,158,199,119,209,148,242,85,5,202,129,201,201,13,115,105,235,217,191,239,145,159,242,149,204,205,221,220,31,51,247,158,
111,123,168,56,211,196,195,249,163,248,89,76,239,79,252,94,8,4,218,79,244,172,178,138,159,79,213,241,53,239,139,132,
255,0,10,191,175,254,37,242,187,58,172,177,33,27,31,11,118,223,162,213,142,98,244,171,174,133,239,102,221,198,211,240,
89,76,218,244,146,252,49,57,153,213,207,124,120,101,174,108,217,120,249,90,185,121,74,75,194,122,190,39,158,223,6,114,
154,194,91,138,126,248,155,153,78,227,43,29,200,253,212,255,0,213,106,209,153,127,136,245,47,123,59,93,196,93,101,13,
127,212,151,225,137,167,158,52,154,124,52,147,206,95,244,173,249,70,218,158,175,137,213,111,140,147,167,132,191,28,255,0,
226,111,100,217,26,204,172,255,0,251,83,255,0,85,171,143,154,197,188,66,232,94,246,118,251,128,173,24,101,18,255,0,
185,47,116,77,28,254,253,116,184,81,29,178,255,0,165,114,50,88,218,85,61,71,83,190,117,77,58,88,43,127,63,192,
220,232,249,207,143,47,215,19,248,200,253,64,180,103,105,58,208,232,248,157,158,245,211,148,50,236,67,126,145,126,20,101,
207,206,116,153,102,140,255,0,213,15,212,114,195,37,73,87,151,71,197,28,173,243,164,234,101,84,31,253,79,248,72,212,
232,245,193,173,197,46,121,69,254,165,191,60,87,240,126,179,170,222,182,106,62,55,127,228,248,157,60,236,246,73,147,156,
90,120,84,197,251,87,19,40,77,98,85,248,153,232,119,195,156,42,100,146,113,244,144,248,158,123,36,151,179,18,174,32,
255,0,32,223,215,11,178,205,236,225,14,151,238,60,78,247,114,148,49,88,139,114,23,226,71,123,53,78,227,147,42,7,
252,216,191,89,117,217,108,63,180,199,161,251,143,101,187,92,68,158,71,85,127,52,63,17,203,200,186,78,49,86,121,248,
55,250,194,229,231,55,84,163,211,240,60,238,246,214,120,218,239,254,159,252,145,234,51,35,9,202,21,196,31,193,111,235,
5,212,224,37,253,166,11,247,176,250,22,235,105,183,146,226,26,226,95,137,30,75,44,187,78,106,163,191,202,119,234,149,
220,230,10,248,121,126,248,81,243,93,200,79,71,55,161,210,255,0,11,61,173,68,141,56,117,77,199,8,95,250,165,116,
48,139,211,143,74,247,159,89,196,213,139,194,213,191,34,95,133,158,47,11,141,190,251,80,155,223,239,173,243,46,251,16,
255,0,135,62,131,228,249,61,53,227,152,126,31,57,30,150,88,158,91,38,199,102,158,30,69,213,70,74,232,247,181,176,
243,106,93,15,220,120,10,234,90,136,168,250,226,219,2,8,239,94,146,141,72,202,90,39,197,243,28,21,106,116,124,43,
90,182,30,118,77,68,216,174,202,54,60,61,107,183,99,30,130,178,185,163,193,178,52,149,110,77,1,98,132,209,1,164,
165,202,162,95,66,151,54,104,17,160,221,46,98,233,149,45,178,183,48,112,177,22,86,230,46,36,89,46,75,2,16,88,
244,56,36,184,46,31,95,29,76,184,182,37,19,237,99,224,212,225,164,95,136,212,93,127,64,93,118,46,53,234,193,198,
48,139,233,127,161,237,55,61,91,42,192,98,33,94,174,42,172,95,14,132,18,122,246,171,185,95,214,145,246,60,46,190,
154,187,8,100,208,71,90,35,0,53,175,172,105,107,228,254,214,252,124,171,195,226,104,202,157,71,25,53,126,109,136,253,
65,146,102,84,113,184,40,212,162,167,162,181,39,81,90,82,231,215,183,164,216,181,205,218,181,108,59,68,175,176,184,212,
6,226,195,180,168,245,236,54,91,69,94,90,141,58,156,91,9,165,7,194,177,74,56,173,196,58,102,223,209,117,190,158,
22,180,254,140,27,245,29,94,43,60,203,48,169,186,248,152,70,220,114,87,234,189,205,182,58,57,34,107,216,224,230,184,
7,2,57,130,54,90,36,156,91,79,105,217,82,148,42,193,84,131,186,105,52,249,158,194,193,160,169,115,98,137,109,29,
234,92,104,158,79,59,102,121,114,228,20,209,81,8,95,87,49,46,34,86,151,6,176,115,181,199,19,245,21,220,229,25,
116,113,110,82,169,125,21,197,198,124,223,124,45,217,85,220,237,58,52,240,106,46,172,238,222,146,189,162,184,109,117,181,
236,232,103,207,231,233,3,52,204,239,19,17,16,14,200,99,107,126,155,93,122,74,121,46,18,63,82,253,45,159,23,197,
239,155,186,28,70,165,95,69,127,44,98,190,13,246,156,202,156,197,142,214,95,194,177,122,217,111,196,58,103,88,174,92,
48,84,33,244,96,151,168,243,216,173,212,102,216,164,213,124,84,218,254,167,99,154,249,30,247,23,61,197,196,243,38,229,
114,84,82,216,116,147,169,41,187,201,221,243,158,131,38,101,201,51,54,105,134,133,206,116,116,140,6,106,185,91,252,156,
77,248,199,202,118,104,239,112,92,76,110,37,97,168,202,171,224,217,210,119,155,155,201,42,231,88,250,120,42,127,89,235,
230,92,44,251,131,195,27,104,224,133,177,66,192,25,28,77,224,198,129,96,209,228,11,231,147,155,156,156,229,181,159,178,
48,184,90,120,90,48,195,210,86,140,82,73,115,34,55,178,196,228,88,199,52,177,211,64,249,231,120,100,113,180,189,238,
60,128,23,37,103,8,185,181,24,237,102,154,245,233,225,233,202,181,87,104,197,54,223,18,90,217,240,172,201,142,75,143,
227,243,87,60,145,29,244,68,195,248,12,28,7,237,61,229,125,7,1,131,142,22,138,166,182,240,244,159,143,55,89,186,
42,185,246,99,83,25,63,163,178,43,138,43,98,248,190,118,114,2,230,51,205,162,84,41,238,58,47,194,91,89,155,189,
245,169,136,62,155,13,111,95,103,112,116,167,104,135,167,198,253,21,213,230,248,207,23,160,244,126,148,181,47,137,239,55,
188,220,251,206,51,88,248,69,122,116,252,233,124,23,173,159,87,46,47,36,184,220,157,239,218,188,33,250,187,128,161,7,
146,201,51,91,60,254,113,197,6,15,148,106,36,97,180,243,253,226,61,236,110,225,185,243,11,253,11,178,202,176,254,49,
137,138,123,22,183,234,60,94,239,179,149,148,100,181,103,15,167,83,204,143,76,182,191,82,191,97,243,12,163,130,140,123,
53,211,81,202,15,130,180,245,181,4,114,141,187,145,229,59,15,58,246,24,252,82,195,80,149,78,30,14,147,243,118,229,
178,57,231,121,149,44,28,126,139,215,46,104,173,189,221,44,251,180,146,25,101,47,34,221,128,112,3,128,3,184,13,151,
207,37,39,38,219,218,126,198,161,74,20,105,198,149,53,104,165,100,185,145,93,173,197,98,109,101,73,228,21,23,22,230,
130,228,61,177,201,25,100,128,57,142,5,174,7,152,60,81,54,157,209,140,227,9,197,194,162,186,122,159,67,218,126,127,
198,40,14,23,143,85,225,228,147,212,202,230,130,121,139,236,125,22,95,72,194,214,240,244,99,83,141,31,138,243,236,181,
229,153,141,124,19,250,146,107,213,193,217,99,69,114,14,164,251,78,69,194,142,15,147,99,15,102,154,138,210,42,101,60,
195,109,226,55,204,9,62,87,47,19,156,226,188,61,125,5,178,58,189,124,39,233,237,236,247,61,228,188,177,98,106,175,
226,86,243,159,52,126,170,248,250,207,72,10,233,236,125,41,72,184,32,133,129,177,89,159,32,233,27,22,21,217,159,192,
98,118,168,40,219,163,110,5,231,119,126,193,230,94,219,34,194,248,42,30,18,91,101,238,224,63,49,239,173,158,172,118,
107,226,148,221,225,69,91,253,207,233,117,106,94,163,145,149,48,65,142,102,106,122,57,1,234,26,122,217,200,228,193,196,
121,246,30,117,205,204,49,126,45,69,212,225,216,186,79,45,184,236,129,231,153,157,60,35,94,103,210,147,254,85,183,175,
103,172,251,128,1,182,0,0,6,192,14,0,118,47,3,41,105,107,103,235,202,116,213,36,163,21,100,140,129,195,180,44,
44,110,82,57,185,135,19,110,15,151,170,43,128,213,40,26,33,103,29,79,60,5,190,159,50,229,96,112,239,17,90,52,
248,56,122,14,131,117,57,212,114,108,178,174,51,235,37,104,174,57,61,157,91,95,50,62,51,22,92,204,152,132,189,108,
56,46,37,57,144,151,117,130,157,246,113,230,111,107,47,122,241,20,105,171,57,37,110,115,242,76,114,156,199,25,83,74,
20,103,39,45,119,209,122,219,218,246,29,8,186,62,205,146,16,29,132,62,16,121,205,35,25,245,149,198,158,111,132,134,
217,245,107,59,236,46,247,185,254,39,232,225,154,254,166,163,239,102,113,209,182,101,177,46,142,145,182,227,122,134,159,169,
104,121,238,17,108,111,168,237,97,189,70,127,37,121,66,11,166,107,224,112,171,240,105,48,254,176,77,91,64,247,48,219,
68,51,135,146,124,131,246,174,125,28,82,171,109,24,191,90,177,228,179,44,134,166,95,164,170,214,166,218,213,104,205,73,
245,47,141,142,119,30,43,148,116,68,128,165,204,146,44,27,112,177,185,177,66,229,131,84,185,177,64,187,90,120,168,217,
182,16,102,220,12,113,32,52,18,226,86,153,181,194,118,56,104,73,180,163,180,245,84,84,82,73,131,245,142,0,14,177,
173,250,10,233,235,85,74,165,151,17,244,76,191,1,57,224,212,164,190,178,93,140,244,89,98,133,240,213,212,236,119,99,
126,181,214,102,21,148,163,19,221,238,63,46,149,26,213,185,210,247,153,115,147,92,48,122,70,145,252,227,253,37,97,149,
63,226,73,243,124,78,70,239,162,252,74,132,127,159,254,44,140,139,163,94,32,215,124,152,247,249,203,44,226,254,99,233,
248,26,183,186,182,150,38,60,208,255,0,145,155,59,69,175,45,196,110,47,225,13,225,249,174,90,242,137,90,187,232,238,
57,187,225,209,210,202,224,255,0,157,123,153,200,201,44,115,39,196,93,253,136,248,121,92,185,185,180,147,140,23,79,192,
243,27,221,210,148,42,226,165,205,15,124,141,236,229,35,157,148,95,199,247,248,254,181,199,202,162,150,37,116,51,185,221,
253,73,75,38,151,245,195,222,114,114,49,253,217,136,118,245,13,253,117,204,206,62,140,58,95,184,243,91,220,63,227,226,
191,162,63,136,235,102,151,3,147,43,1,60,29,31,235,133,195,203,87,246,152,250,253,199,165,221,164,180,178,42,233,241,
195,241,35,129,145,28,214,230,26,167,19,252,213,223,174,213,216,231,41,248,24,244,252,25,226,183,182,148,99,153,86,127,
244,223,226,137,223,204,179,151,100,236,76,127,202,31,172,23,93,151,194,216,154,125,63,6,123,93,215,98,28,178,76,90,
254,85,248,162,121,76,140,226,51,180,70,255,0,200,75,250,171,184,206,23,246,87,210,189,231,205,247,183,155,242,244,31,
242,84,252,39,189,199,222,231,101,60,76,255,0,211,63,234,94,115,4,173,136,167,210,143,179,110,158,114,158,77,139,111,
209,203,220,124,231,40,198,70,117,195,201,63,132,255,0,252,183,47,81,153,203,251,44,253,94,244,124,43,112,212,218,207,
112,173,241,203,240,72,250,29,75,219,224,85,34,247,61,68,151,249,133,121,154,107,207,143,74,247,159,113,197,205,120,10,
171,249,39,248,89,243,204,169,102,230,188,56,223,110,179,253,37,122,108,203,94,30,127,190,19,225,187,138,106,57,198,21,
243,255,0,197,159,66,150,163,254,31,81,110,112,73,250,165,121,168,195,207,143,74,247,159,111,173,138,254,205,86,220,137,
126,22,124,231,45,151,156,203,133,186,199,247,246,125,69,122,124,122,94,2,162,230,103,194,183,36,228,243,92,28,191,158,
62,230,125,38,161,174,126,19,88,7,245,18,113,252,210,188,180,26,85,35,210,189,231,222,177,49,148,240,117,215,242,79,
240,179,196,229,152,26,51,22,31,204,234,227,250,5,119,249,132,223,129,159,239,132,249,38,228,48,241,142,103,133,233,255,
0,139,61,134,97,141,223,114,24,136,111,245,95,180,46,143,3,37,227,48,191,25,244,253,212,83,151,145,113,74,60,159,
138,52,242,62,166,224,18,130,63,156,147,254,80,183,231,22,117,87,65,214,239,112,229,28,190,105,250,71,238,71,23,20,
97,147,61,212,19,176,240,182,125,109,92,252,59,209,194,71,161,252,79,39,156,83,240,187,160,171,125,158,18,62,248,158,
242,190,11,80,86,146,118,48,203,250,165,121,218,51,188,225,210,189,231,217,115,60,62,142,27,16,223,34,127,133,159,51,
203,13,35,54,97,164,13,129,119,254,91,151,171,204,95,246,122,159,190,20,124,3,113,209,107,56,194,53,198,255,0,4,
143,87,90,53,96,181,215,184,189,59,199,208,186,122,78,213,97,110,52,125,31,48,142,150,7,17,126,24,75,220,121,172,
181,0,102,100,167,112,219,239,114,255,0,229,149,218,99,231,122,18,233,94,243,193,110,71,15,161,154,82,107,147,63,192,
206,198,46,243,247,59,94,7,245,39,235,11,133,133,95,198,135,73,233,243,234,143,201,152,149,252,191,20,112,50,203,255,
0,227,142,255,0,178,203,191,152,46,199,48,95,194,245,163,198,238,66,163,241,247,255,0,110,167,185,27,152,221,159,150,
170,237,216,223,215,11,70,15,85,120,250,253,199,105,186,59,84,202,235,127,183,241,35,14,84,136,28,54,185,196,239,214,
70,7,161,203,102,101,47,62,30,191,129,198,220,77,5,226,184,151,195,120,123,164,96,156,117,125,34,211,187,151,85,254,
135,45,144,119,193,73,115,252,81,194,196,47,7,186,106,82,254,95,248,200,156,197,40,56,52,61,189,127,250,74,152,24,
255,0,17,244,124,75,186,170,233,224,105,255,0,95,252,89,108,12,135,229,155,13,239,82,255,0,213,106,152,205,85,253,
75,222,204,247,58,244,242,173,94,146,95,134,39,30,29,78,206,109,113,237,119,208,210,185,211,213,134,183,239,105,229,240,
247,150,120,164,248,223,100,89,181,141,88,225,7,183,172,111,237,90,112,159,222,122,153,217,238,134,207,5,254,232,252,76,
88,85,253,230,34,255,0,203,31,168,44,241,63,222,250,142,54,75,117,129,127,212,253,200,230,227,55,247,197,183,254,173,
171,149,132,250,30,179,161,221,5,252,101,127,74,58,34,250,96,254,237,159,170,23,27,143,165,251,206,242,59,41,255,0,
76,127,10,56,113,255,0,15,111,247,131,235,92,249,125,15,81,228,41,127,136,143,245,124,78,181,88,251,196,255,0,154,
229,195,167,181,30,147,26,191,135,83,161,156,97,193,115,143,44,150,163,118,146,178,42,120,158,199,53,238,212,224,118,176,
228,180,84,164,230,211,59,76,14,99,75,13,9,69,166,238,238,99,173,169,142,170,86,56,7,48,53,186,108,69,249,172,
169,83,112,77,26,115,12,101,60,84,227,37,117,101,99,110,12,70,158,58,120,227,44,148,232,110,155,139,110,180,207,15,
39,38,206,203,15,155,208,167,78,16,105,234,86,224,53,42,230,130,166,182,73,245,61,186,205,237,166,246,250,86,234,113,
148,34,163,196,117,184,220,69,28,77,121,214,187,90,78,246,183,234,117,6,55,70,39,15,49,79,198,252,7,181,112,222,
18,118,181,209,232,150,232,176,170,166,158,140,187,59,205,10,10,154,90,58,230,212,153,37,118,144,124,80,193,204,91,181,
114,107,83,157,72,104,216,233,242,204,102,31,7,136,141,119,38,237,125,86,227,93,38,221,126,43,73,93,70,32,6,102,
120,225,215,44,7,151,151,189,105,161,134,157,41,105,106,59,44,207,59,195,99,168,170,41,201,107,190,197,197,210,102,162,
197,104,105,104,34,167,119,132,60,176,184,147,160,11,220,223,181,97,87,13,82,115,114,86,214,114,50,236,235,7,133,195,
66,140,180,155,141,248,23,11,191,25,49,98,216,116,88,155,43,116,213,58,70,184,27,105,104,4,90,221,170,75,13,86,
84,221,61,86,245,155,40,231,120,10,88,168,226,237,55,36,239,178,54,217,110,59,153,113,60,118,143,18,167,108,37,147,
198,214,189,175,184,104,60,57,113,88,97,240,115,162,220,181,61,70,236,231,116,184,92,202,156,105,90,81,73,167,177,112,
122,203,77,141,97,243,225,181,20,182,169,105,153,186,117,104,4,13,239,218,164,112,149,35,56,207,86,163,101,125,208,224,
171,225,106,225,237,36,230,173,123,45,90,239,198,96,194,107,112,220,57,243,185,211,84,75,214,180,55,104,128,181,141,254,
82,217,137,163,86,178,86,73,91,159,244,56,153,30,99,129,203,165,82,82,148,165,164,146,250,41,90,206,252,163,163,93,
142,225,53,152,57,161,215,85,25,50,182,77,125,80,119,0,118,182,174,245,198,163,131,173,78,167,132,212,245,53,183,244,
59,204,203,116,185,110,51,4,240,151,156,124,232,202,250,41,236,79,131,73,113,150,193,49,204,23,11,138,165,146,73,91,
55,93,163,118,194,214,219,77,255,0,181,222,177,197,224,235,215,113,105,37,107,240,190,31,81,158,231,183,71,149,101,113,
171,9,202,164,244,244,118,65,43,104,223,249,159,25,155,22,204,24,62,35,65,21,52,102,182,29,18,245,154,157,19,93,
125,173,111,140,176,195,96,171,209,155,155,179,186,182,215,220,114,179,189,212,101,121,142,30,20,33,225,33,163,45,43,184,
197,223,85,173,244,145,92,27,30,194,48,209,80,217,36,172,148,74,89,107,66,214,219,77,255,0,181,222,174,47,5,90,
182,141,146,86,191,11,225,245,24,100,27,165,203,50,223,10,167,41,203,79,71,234,69,90,215,254,103,182,230,230,43,152,
240,76,79,15,134,148,58,178,46,174,83,38,163,11,93,125,173,107,106,90,48,216,10,244,102,230,236,238,173,183,244,59,
76,235,117,153,78,103,134,167,135,78,113,209,150,149,244,83,190,171,91,233,34,216,70,99,192,112,186,105,98,47,174,144,
201,32,121,34,22,182,219,90,223,25,76,86,3,17,94,73,234,86,231,125,198,121,30,235,114,108,174,148,233,222,164,180,
157,254,132,87,5,185,76,182,33,153,114,214,33,93,4,242,154,246,117,76,209,97,11,77,247,191,202,74,25,126,38,140,
28,85,181,243,254,134,121,174,235,242,44,194,189,58,211,240,139,69,91,232,174,59,242,142,228,153,203,41,98,52,108,165,
174,56,139,99,14,14,37,144,180,157,191,73,112,233,101,56,154,51,211,77,117,158,135,31,190,6,73,152,97,213,9,198,
118,77,61,113,92,30,179,163,134,230,62,138,240,218,58,129,29,94,96,235,228,123,93,97,71,30,155,1,109,207,89,197,
103,95,46,197,86,182,151,1,192,203,183,105,148,229,206,74,132,117,74,205,222,247,186,212,173,193,176,243,89,147,51,101,
172,82,72,133,60,248,139,27,22,160,210,105,218,73,6,220,124,110,229,187,5,151,98,40,95,82,119,231,253,14,22,233,
55,99,147,230,170,159,157,56,184,95,100,19,219,211,37,196,107,97,57,159,0,195,240,231,210,75,225,211,106,148,200,29,
213,53,182,184,2,223,27,185,103,137,203,177,21,102,166,172,181,91,107,238,53,100,123,177,201,178,252,52,176,213,60,36,
175,39,43,232,197,109,73,114,159,17,135,25,199,50,254,40,218,112,217,107,225,234,67,191,144,107,239,123,127,104,118,45,
152,76,30,34,134,149,210,119,183,11,238,56,155,160,221,22,75,154,42,74,50,169,29,13,47,169,23,123,219,249,215,17,
24,126,100,193,112,220,36,209,222,186,82,101,116,186,196,45,111,16,5,173,168,246,37,124,5,122,213,60,38,165,170,219,
95,113,134,87,186,220,171,45,193,188,47,241,37,231,57,95,70,43,106,74,214,210,124,71,51,31,198,240,204,102,42,102,
70,250,200,76,37,231,198,137,166,250,173,253,174,229,203,193,97,42,225,220,155,179,189,184,120,189,71,159,221,62,232,112,
25,196,104,198,155,156,116,52,182,197,59,233,91,249,185,140,184,30,97,160,194,240,167,81,201,21,84,196,202,233,53,181,
173,111,16,7,11,247,44,49,152,26,149,234,105,166,150,171,28,157,206,110,163,7,149,97,30,26,113,156,188,231,43,164,
150,212,150,203,243,20,199,241,218,28,102,42,54,70,202,136,122,141,119,46,104,118,173,86,236,61,203,44,22,14,166,29,
201,182,157,237,216,107,221,62,233,112,121,196,104,70,17,148,60,30,150,212,157,244,173,196,249,141,188,187,153,240,252,23,
13,158,150,72,106,103,50,203,214,106,104,107,109,226,129,109,207,114,209,143,203,234,98,102,166,154,86,86,59,45,202,110,
195,7,146,225,106,97,234,66,83,210,150,149,213,151,2,92,44,156,197,153,232,49,172,38,42,72,160,169,129,209,205,214,
234,112,107,129,241,72,228,123,212,192,229,213,48,213,28,219,78,234,221,166,91,170,221,142,19,58,193,195,13,78,18,131,
140,180,174,236,248,26,224,124,230,142,92,199,105,176,70,214,9,34,168,159,194,52,1,160,6,218,215,237,61,235,145,142,
193,203,19,163,102,149,174,116,251,149,221,29,12,147,195,233,198,83,240,154,59,44,173,107,241,190,115,111,26,204,212,184,
166,6,250,24,233,170,98,38,70,72,30,237,36,11,95,109,143,122,211,132,203,231,66,170,168,218,122,154,59,61,208,110,
191,15,154,96,37,131,133,57,69,185,70,87,118,107,85,248,159,57,135,46,226,244,120,69,69,68,147,182,121,132,177,134,
0,198,1,107,58,252,202,217,143,194,207,17,24,168,217,89,156,77,202,103,184,92,162,173,90,149,148,165,167,20,181,36,
182,59,240,179,173,138,230,28,43,20,193,36,160,17,85,66,94,246,187,89,99,93,107,27,240,184,92,44,54,6,181,10,
170,165,211,181,207,77,157,238,171,46,205,48,19,193,40,206,13,184,187,217,61,142,251,46,141,28,11,17,195,176,90,217,
167,50,212,204,36,139,171,176,132,54,222,48,55,248,221,203,145,140,161,87,19,21,27,37,103,125,191,161,211,238,107,53,
192,228,181,234,86,114,156,244,163,163,244,82,182,180,249,76,236,215,102,124,51,17,194,39,160,38,170,33,40,3,95,84,
29,107,16,120,95,185,112,104,229,213,104,212,85,53,59,115,254,135,170,204,119,101,151,230,56,42,152,55,167,29,59,107,
209,78,214,105,236,210,230,52,48,169,48,154,60,86,42,207,12,170,127,87,127,20,211,134,222,224,142,58,187,215,35,19,
26,213,41,184,104,173,124,255,0,161,211,100,181,114,220,30,50,24,175,13,55,163,125,90,9,109,77,114,159,25,232,253,
243,195,42,41,228,141,179,76,221,108,45,185,139,133,197,187,87,89,226,245,96,211,105,106,231,61,223,150,50,252,69,41,
211,140,228,180,147,95,71,141,91,140,215,194,176,124,58,42,218,121,157,138,72,68,78,14,35,193,237,123,121,214,236,70,
38,114,140,163,163,183,156,234,178,172,151,11,66,189,42,170,187,122,13,59,104,218,246,245,158,250,138,147,41,76,208,42,
49,154,152,238,14,173,52,97,246,63,60,46,166,210,225,61,203,168,154,126,14,17,125,50,183,193,158,111,56,96,25,105,
185,110,103,225,216,180,210,74,193,118,177,212,186,110,79,126,162,187,12,14,38,106,170,190,187,158,75,116,249,61,26,152,
9,180,148,44,157,172,244,190,8,249,35,240,144,231,29,50,184,159,204,255,0,117,234,22,38,220,7,195,234,100,138,79,
84,187,63,83,19,176,151,183,153,249,171,53,137,76,227,79,36,148,120,123,12,71,13,119,13,103,230,172,252,97,28,119,
148,75,143,176,188,120,68,146,58,218,236,59,75,10,143,20,145,157,60,142,115,118,210,213,208,204,163,3,32,217,213,0,
127,134,226,181,188,103,18,237,57,113,220,227,78,210,169,111,246,178,231,6,133,162,230,185,167,184,66,229,60,106,79,234,
246,163,55,144,82,134,191,15,247,36,98,56,93,56,248,213,214,255,0,5,222,213,159,140,75,130,61,167,29,228,212,22,
218,255,0,113,247,145,239,101,41,185,240,239,254,201,246,167,140,79,147,218,98,242,124,59,255,0,63,238,190,243,27,176,
218,86,139,138,210,127,193,62,213,154,175,55,245,123,77,21,50,156,58,87,85,190,235,239,53,164,163,132,2,91,80,79,
248,103,218,182,42,175,139,180,225,84,192,211,138,186,169,247,127,83,98,26,28,42,25,24,234,236,73,242,183,139,163,163,
140,185,222,77,78,176,31,74,215,42,213,165,117,78,22,231,111,224,181,156,202,57,118,93,69,169,98,177,14,75,133,83,
139,111,163,74,86,138,237,177,232,168,115,134,17,129,68,70,9,149,224,108,214,254,19,87,47,89,39,164,13,188,214,93,
125,108,182,182,39,85,122,186,184,146,178,253,244,158,179,1,187,28,183,38,179,202,242,245,165,202,169,45,41,118,45,94,
171,24,230,233,43,49,201,41,123,69,20,99,176,69,171,235,41,28,135,10,149,157,223,172,217,91,125,172,246,114,188,116,
34,184,180,111,239,108,231,207,158,51,53,71,199,197,100,96,181,173,19,90,207,168,46,77,60,163,9,15,242,239,211,118,
116,184,189,241,119,67,136,86,150,41,199,250,82,143,185,28,90,156,70,186,172,147,83,91,81,53,248,245,146,23,125,101,
115,169,208,167,79,232,69,47,81,229,113,121,174,51,23,119,136,173,41,223,142,77,251,217,219,201,24,31,191,121,162,38,
204,203,210,211,253,250,99,110,32,29,155,231,54,30,75,174,14,109,139,241,106,13,167,173,234,95,190,99,212,239,127,185,
231,157,102,212,225,81,127,14,30,116,186,22,197,235,122,186,46,125,180,139,243,94,2,231,235,139,113,16,65,28,214,75,
89,54,21,146,86,67,19,229,153,225,145,177,165,206,113,224,0,23,37,85,23,39,163,29,172,215,90,188,40,66,85,106,
59,70,41,182,248,146,214,207,130,230,60,101,248,238,98,168,196,29,168,49,199,76,77,39,226,176,124,81,251,124,235,232,
152,12,42,194,209,141,53,235,233,63,26,238,171,62,158,121,153,85,198,203,99,118,138,226,138,216,190,47,157,179,149,101,
203,60,224,178,160,1,186,151,42,71,219,242,70,10,236,189,148,219,215,55,69,110,32,27,81,56,35,118,51,140,108,244,
29,71,188,142,197,226,243,172,111,135,169,224,160,252,216,251,207,211,123,216,110,109,101,152,31,29,173,31,226,213,215,209,
30,5,235,218,207,64,92,111,117,210,36,125,65,200,129,33,77,18,105,158,11,164,172,127,169,163,143,2,167,121,18,76,
4,147,144,120,51,147,124,231,127,32,29,171,209,100,24,45,41,60,68,182,45,75,167,140,248,206,251,123,166,84,104,199,
39,160,252,233,218,83,254,158,8,250,222,183,204,151,25,242,222,37,122,227,243,214,210,193,70,100,137,2,231,185,67,35,
238,185,95,6,247,131,40,83,80,72,192,218,153,63,116,84,219,229,184,108,223,209,109,135,148,149,225,115,108,95,140,98,
29,182,45,72,253,89,189,230,231,188,143,149,69,212,86,171,83,206,151,55,18,245,46,214,116,245,89,117,214,61,187,149,
139,9,46,84,104,41,92,249,39,72,152,184,196,51,48,162,133,247,138,140,22,109,192,188,252,111,70,195,204,189,158,71,
133,240,52,52,229,182,90,253,92,7,230,157,244,243,197,152,102,190,41,73,249,148,85,186,100,254,151,86,165,234,61,127,
71,184,51,176,188,174,107,231,140,54,122,242,36,23,226,34,31,23,210,110,239,66,234,51,220,95,132,170,168,197,234,143,
188,250,6,245,25,7,137,224,37,152,213,94,117,93,159,210,187,222,191,82,61,102,178,186,45,19,235,58,68,135,18,59,
144,92,157,64,41,98,222,196,25,54,178,40,152,185,149,212,86,90,36,210,185,242,222,146,176,227,14,55,79,136,180,109,
83,30,151,126,115,118,250,136,94,183,32,175,165,74,84,185,47,222,126,118,223,119,42,240,24,250,88,232,236,171,27,62,
152,234,237,77,28,92,169,131,12,103,51,193,77,32,188,17,253,250,111,204,28,188,230,195,206,187,28,203,21,226,212,28,
214,215,169,116,158,63,113,89,7,151,51,74,120,121,125,5,231,79,250,87,7,173,217,122,207,181,58,75,188,147,96,78,
251,112,94,10,215,63,90,41,40,234,90,136,47,230,18,196,211,53,49,92,71,222,204,30,162,183,67,228,123,27,247,182,
49,165,197,207,59,52,88,119,173,248,106,30,26,170,167,199,183,163,132,235,115,172,219,201,152,26,184,180,155,148,86,164,
147,109,201,234,138,178,231,219,204,124,150,155,40,102,92,90,169,211,201,70,248,140,164,200,233,106,79,87,114,77,201,177,
220,249,130,246,85,51,76,45,8,232,169,94,218,172,181,254,135,230,156,38,225,115,252,214,171,171,58,46,58,87,147,148,
252,219,223,91,118,126,115,245,35,232,217,75,45,71,150,232,231,18,76,217,234,167,112,213,35,90,64,107,71,6,139,247,
146,73,242,47,51,154,102,30,56,226,162,173,21,239,62,221,184,93,199,252,156,133,89,85,154,157,73,219,90,78,201,46,
13,124,250,223,168,244,123,16,186,163,223,182,86,250,86,123,76,52,172,101,134,178,106,115,120,165,115,59,219,197,52,120,
140,37,40,203,233,171,147,37,92,181,31,190,204,247,126,115,137,88,104,179,61,53,107,45,134,187,136,110,226,203,36,107,
114,75,97,175,81,28,117,48,152,230,99,158,206,54,5,195,234,55,91,169,202,80,119,142,223,223,25,195,198,80,165,139,
167,224,235,71,74,61,45,123,154,103,130,198,101,232,242,51,36,102,150,178,90,160,110,122,135,61,183,61,229,235,208,225,
99,153,187,61,36,163,207,111,129,241,156,254,182,225,232,233,83,240,83,149,69,183,65,201,107,231,115,238,103,150,169,173,
192,237,166,143,2,45,55,248,211,213,61,255,0,67,109,245,174,222,157,28,70,217,213,234,138,94,251,159,61,197,102,57,
67,86,194,224,109,207,58,146,151,100,116,125,231,59,67,101,153,206,2,56,154,77,195,90,9,3,187,115,117,201,187,138,
182,211,164,208,141,73,185,36,162,155,216,175,101,205,173,183,110,147,122,44,58,23,143,26,185,141,61,154,9,90,37,94,
75,234,157,173,12,174,148,214,186,201,122,153,189,22,1,28,128,105,196,98,223,251,5,113,165,141,107,234,29,205,29,204,
194,165,173,136,93,76,232,71,147,164,115,1,247,210,144,95,184,174,60,179,68,159,208,103,115,75,112,115,148,111,227,48,
234,102,229,38,80,99,101,1,248,205,45,199,201,99,138,211,83,52,109,106,166,251,14,207,7,184,88,198,126,118,46,23,
92,74,71,208,242,174,95,203,47,132,83,226,248,249,166,140,63,83,164,138,145,210,240,28,155,168,46,146,190,34,164,234,
94,214,93,103,209,176,25,77,28,54,19,66,155,85,90,119,219,162,187,83,59,78,162,202,24,115,139,168,241,202,137,75,
133,136,52,122,71,235,149,196,154,157,75,92,244,24,74,180,240,178,110,48,74,250,190,149,254,8,243,153,133,184,46,35,
78,200,91,95,35,122,183,235,185,130,247,218,221,171,147,131,85,40,201,201,45,167,85,186,25,97,179,42,81,165,82,122,
58,46,250,149,248,45,204,113,240,186,156,39,4,117,65,240,169,166,235,116,141,160,211,107,95,191,189,114,113,52,234,226,
116,117,37,110,115,165,201,49,153,126,75,42,173,212,114,211,182,200,218,214,191,63,57,175,142,99,120,78,39,135,182,147,
175,169,139,76,129,250,186,157,92,1,22,227,222,182,224,240,149,168,207,78,201,234,227,253,14,38,232,247,69,151,102,120,
104,225,156,229,27,74,247,208,190,196,215,26,227,53,240,60,91,8,194,13,75,157,61,76,194,102,181,182,16,6,218,196,
255,0,107,189,108,198,97,171,98,52,82,73,91,159,244,56,123,156,206,242,188,161,213,148,167,41,233,164,190,130,86,181,
255,0,153,241,140,119,31,194,113,76,21,244,17,154,152,139,164,107,245,186,32,109,99,217,169,48,120,42,212,42,170,142,
207,83,225,253,11,186,77,211,229,153,166,6,88,56,105,198,242,139,187,138,123,31,22,145,199,193,113,92,59,4,169,169,
121,150,166,118,205,24,101,155,8,109,172,235,252,165,206,197,225,170,226,99,21,100,172,248,255,0,67,203,110,127,58,192,
228,149,106,205,202,115,83,138,90,162,149,172,239,202,102,108,99,50,225,184,150,7,61,3,27,85,19,164,45,58,204,96,
129,99,126,213,175,11,151,213,163,85,84,118,118,191,239,97,202,207,119,95,129,204,176,21,48,80,83,139,150,142,187,39,
107,59,242,142,86,5,137,209,224,184,132,213,14,53,21,2,72,122,187,54,48,203,120,192,223,115,220,185,152,204,60,241,
48,81,86,86,119,219,250,30,111,115,121,198,23,37,196,206,188,180,166,165,29,29,81,75,133,62,25,62,35,171,136,230,
156,58,187,4,170,162,20,245,44,116,204,13,15,112,105,3,112,123,123,151,14,134,93,82,149,88,212,186,212,122,92,211,
118,120,28,118,2,182,17,83,154,115,86,77,217,219,90,124,124,199,51,47,226,148,88,62,54,218,233,91,52,205,108,111,
102,150,176,3,227,11,118,174,94,55,13,83,17,75,193,171,45,104,243,219,151,206,112,153,54,61,99,42,41,73,40,201,
89,36,182,171,113,157,236,79,59,225,181,152,69,85,19,104,234,227,51,68,99,214,116,155,95,186,235,174,195,229,21,105,
212,141,71,36,236,239,194,123,60,223,124,92,6,51,5,91,9,26,83,142,156,92,111,230,187,95,154,231,149,194,177,74,
92,47,29,167,196,9,158,81,9,39,64,96,4,221,164,113,191,122,237,241,56,105,215,165,42,122,149,251,207,156,100,185,
206,31,44,204,41,99,124,233,40,55,170,201,94,233,173,183,231,59,239,206,184,107,227,149,190,13,88,53,177,205,224,211,
107,130,59,123,215,92,178,154,169,167,117,193,198,123,73,239,133,129,156,39,31,7,63,57,53,245,120,83,92,124,231,156,
193,234,232,112,236,94,154,178,74,138,151,136,93,171,75,97,27,236,71,202,239,93,166,42,149,74,212,229,4,150,190,127,
208,240,185,22,59,7,151,99,104,226,170,78,77,65,222,202,11,137,174,87,57,235,217,155,240,19,77,44,111,109,109,223,
27,152,15,84,221,174,45,127,140,186,87,149,226,20,147,213,183,143,244,62,157,79,119,89,51,163,58,114,85,47,40,181,
244,86,171,171,114,142,78,21,91,151,240,236,66,154,164,214,214,188,66,240,253,62,10,209,123,14,221,107,153,137,163,136,
173,9,71,69,43,243,254,135,153,201,179,28,151,46,196,210,196,58,181,30,131,78,222,13,43,217,113,233,179,210,75,157,
114,219,168,166,129,190,30,58,198,57,151,234,70,215,22,191,198,93,92,114,156,74,146,147,182,167,199,250,30,242,182,248,
89,28,232,78,146,240,139,73,53,244,87,10,183,40,226,225,120,174,90,161,173,130,161,213,152,139,204,70,246,240,86,139,
237,111,151,222,187,12,70,23,19,86,14,54,90,249,223,113,228,50,172,239,36,192,215,167,91,194,84,150,131,191,208,138,
190,171,114,223,25,235,227,205,221,30,86,96,211,210,98,53,88,204,70,70,233,180,84,108,112,59,246,153,2,235,169,229,
56,152,77,78,234,232,245,120,237,240,114,108,70,26,120,85,9,104,73,89,221,89,252,75,80,102,126,141,48,200,93,5,
53,110,58,232,156,226,242,77,12,97,192,247,14,179,130,207,17,150,98,107,77,73,156,124,163,119,89,70,93,135,149,42,
81,122,221,207,51,89,142,229,39,227,18,87,69,81,137,56,186,81,37,141,51,71,2,54,248,221,203,149,79,5,138,84,
213,61,91,45,183,244,58,156,86,233,178,26,184,185,98,219,169,119,37,39,230,46,11,106,190,151,49,209,168,233,3,2,
168,130,88,186,186,225,214,49,205,191,84,54,184,35,229,119,174,21,60,146,188,26,149,214,174,127,208,244,184,173,244,50,
124,69,57,210,209,168,180,147,95,69,112,171,114,142,6,25,138,96,24,118,41,79,89,215,214,200,33,191,139,224,237,23,
187,72,227,175,189,118,56,140,54,38,181,57,66,201,95,157,241,244,30,55,39,206,178,92,187,23,75,21,167,82,90,23,
213,161,21,123,166,182,233,243,155,181,249,179,1,158,142,104,35,21,236,235,35,44,191,84,211,107,139,124,165,199,163,150,
98,35,37,39,109,79,141,247,29,174,103,187,124,158,189,10,148,105,248,69,164,154,250,49,213,127,247,28,172,47,24,193,
232,113,40,234,93,81,93,43,88,215,55,79,131,181,183,187,72,227,172,246,174,110,39,11,90,172,28,18,75,214,251,143,
59,147,103,217,102,7,21,28,68,167,82,73,38,173,161,21,181,53,183,77,241,155,149,185,139,5,159,13,169,165,104,173,
6,102,104,14,116,109,179,119,7,229,119,46,61,44,5,120,206,51,118,213,206,251,142,211,48,221,94,83,95,11,87,15,
31,8,156,213,174,227,29,90,215,243,28,156,51,19,195,168,49,3,80,100,168,149,166,39,199,97,16,105,241,128,223,227,
46,110,35,15,86,172,52,108,150,180,246,241,122,143,53,148,103,24,28,6,37,214,114,148,150,140,163,244,82,250,86,215,
244,153,154,191,26,195,42,112,201,169,25,225,76,50,1,227,22,52,218,196,30,23,238,88,81,194,85,133,69,55,109,95,
190,35,147,153,238,135,47,196,225,39,134,134,154,114,182,187,39,177,167,202,230,48,97,56,237,6,23,75,81,11,141,76,
166,87,181,192,136,195,109,96,123,251,214,204,78,14,165,121,70,90,149,175,195,250,28,60,147,116,152,60,174,149,90,82,
210,150,155,139,250,41,90,215,254,110,115,12,184,189,4,217,134,60,79,85,72,12,110,158,175,171,27,236,71,27,247,172,
227,133,169,26,46,150,174,191,208,227,86,207,112,117,115,40,230,23,146,73,90,218,43,137,173,186,92,229,113,44,79,15,
175,161,108,0,212,70,90,240,253,69,128,242,35,181,92,62,30,173,41,105,106,102,25,190,115,129,199,208,84,83,148,108,
239,123,39,193,110,50,248,110,53,65,65,134,138,71,9,223,105,29,38,176,192,56,128,56,95,185,99,136,194,84,171,61,
61,91,44,109,202,119,65,130,192,97,86,25,233,63,57,202,246,92,41,45,151,230,53,161,175,160,139,25,240,227,36,239,
3,87,137,213,129,196,17,198,235,108,232,84,149,63,7,101,214,112,48,249,158,10,150,59,199,28,164,246,234,209,75,106,
183,25,24,134,35,71,89,73,212,176,204,195,172,58,229,160,240,191,122,180,48,243,167,45,39,99,28,211,55,194,227,40,
248,40,105,45,105,235,75,130,252,230,42,92,70,154,150,139,193,207,90,243,172,190,225,160,114,3,183,185,103,82,132,167,
61,35,143,130,205,112,248,106,30,5,221,235,111,98,92,9,113,243,26,245,213,20,245,117,34,86,186,70,89,161,182,45,
7,135,157,109,163,78,84,227,99,129,153,98,232,226,234,248,72,182,181,37,179,245,54,134,39,76,4,127,123,146,236,107,
91,203,123,0,22,159,23,158,189,103,100,179,172,58,81,243,94,164,151,7,2,72,230,7,70,218,129,40,115,182,118,171,
91,189,114,172,237,99,207,170,144,85,124,34,124,55,217,206,109,203,95,20,177,200,208,215,141,64,142,75,76,104,180,211,
59,42,249,157,58,145,148,82,122,205,48,88,7,23,122,22,251,51,171,82,135,31,97,69,145,199,10,129,201,1,23,40,
5,208,183,23,80,11,247,37,139,114,65,70,84,201,14,82,198,73,147,169,75,25,105,18,28,150,42,153,58,148,177,146,
152,191,106,23,72,182,171,41,99,37,34,117,158,213,44,102,170,19,173,44,93,49,172,221,52,71,132,99,172,41,97,225,
24,235,54,75,15,8,4,132,115,77,18,170,205,14,180,246,166,136,240,172,158,180,166,136,240,204,142,177,52,71,132,39,
90,150,47,132,26,238,82,195,78,228,130,212,42,146,44,28,222,97,77,102,197,36,72,44,236,83,89,146,113,44,52,94,
246,81,220,206,58,37,245,51,228,172,108,205,186,81,226,46,215,70,63,3,233,81,167,198,109,132,224,184,12,157,100,100,
124,64,176,209,124,102,239,9,14,33,214,71,125,152,19,69,143,9,14,34,194,118,95,226,15,74,154,12,216,177,17,226,
46,217,99,182,237,11,23,22,109,141,104,113,25,4,141,213,236,88,184,179,116,107,70,230,102,78,0,88,74,7,46,158,
33,35,114,42,192,210,55,224,180,74,149,206,206,142,63,69,155,208,226,101,150,179,150,137,97,238,118,212,51,119,30,19,
118,44,96,183,240,150,137,97,110,118,180,179,215,30,19,51,241,161,36,101,175,1,205,182,224,240,90,214,18,206,232,229,
207,63,85,34,227,61,104,195,29,101,7,89,169,212,204,37,103,42,85,45,107,156,106,56,236,30,150,147,166,142,131,51,
6,29,12,98,248,125,51,131,120,142,175,117,199,120,42,178,127,73,157,204,55,75,129,165,29,116,98,237,205,172,214,155,
51,210,176,233,135,15,165,107,71,6,190,32,72,91,33,151,205,253,41,62,179,131,136,221,118,26,26,169,80,138,92,78,
40,209,147,48,51,81,44,166,167,105,236,12,22,92,152,224,159,11,103,79,91,116,209,109,184,211,138,232,90,141,73,241,
247,185,129,154,34,0,110,52,180,2,22,232,224,146,214,117,149,247,75,38,180,108,173,204,141,55,226,221,96,13,179,0,
181,133,154,1,91,150,26,199,93,83,60,211,86,105,117,88,212,146,162,2,126,42,223,24,72,234,234,226,168,190,3,82,
73,163,190,220,22,216,193,157,117,92,68,47,168,215,116,141,60,10,218,162,206,20,234,197,236,49,58,86,139,133,154,139,
56,211,172,145,174,249,46,182,40,156,58,149,110,97,36,146,179,56,178,109,149,55,89,26,200,66,18,62,133,10,143,179,
228,60,35,222,172,169,28,146,179,77,69,89,235,159,218,27,248,35,209,191,157,120,108,235,21,225,241,14,41,234,142,174,
243,245,86,246,121,15,146,242,136,213,169,27,84,173,231,62,143,170,186,181,250,207,85,169,116,246,62,139,164,78,164,176,
210,60,87,73,24,216,161,192,91,133,66,251,79,89,241,236,119,108,96,239,233,59,122,87,125,144,225,60,45,87,90,91,
35,239,253,15,147,239,179,186,37,130,203,227,150,210,126,125,109,188,208,91,125,167,171,162,231,200,151,180,63,51,177,205,
10,60,234,3,210,100,172,25,184,190,103,140,212,48,58,150,154,211,204,15,225,0,118,111,156,219,205,117,214,230,152,191,
23,160,220,126,147,212,187,207,109,184,77,207,44,231,51,140,42,175,225,67,206,151,58,91,23,173,234,232,185,246,71,205,
36,181,15,154,71,151,23,155,159,42,240,214,63,84,69,217,223,131,136,53,230,233,162,102,170,93,152,113,26,234,124,51,
8,159,17,169,63,122,133,154,136,249,71,144,29,228,236,179,161,70,85,170,42,80,218,206,46,107,153,81,203,48,85,49,
213,254,140,21,250,120,146,231,111,81,240,124,74,190,163,19,197,39,175,169,118,169,102,121,123,187,187,0,238,3,101,244,
58,20,99,70,154,167,29,136,252,113,154,230,85,179,44,93,76,101,119,121,77,221,247,116,37,169,26,161,110,58,244,88,
89,98,102,143,83,144,240,88,241,108,208,217,170,91,170,146,136,10,137,91,109,158,65,241,25,231,119,30,224,87,95,153,
98,214,30,139,182,215,169,30,207,112,219,159,121,198,103,24,205,127,14,159,157,47,83,212,189,111,178,231,215,141,67,158,
231,61,230,238,38,228,246,149,225,92,15,213,74,182,171,17,169,167,154,89,163,91,157,206,110,57,137,12,31,0,169,196,
137,23,141,182,140,31,194,121,217,163,211,186,229,96,240,254,49,90,52,184,246,244,112,157,46,232,179,133,147,229,181,113,
207,108,85,163,207,39,170,43,175,91,230,62,75,150,112,182,102,28,229,75,69,95,44,172,130,89,117,212,203,27,117,57,
172,27,188,142,254,94,82,189,182,47,17,28,45,7,81,112,108,94,227,242,238,71,148,215,207,179,40,97,83,243,166,219,
147,230,219,38,255,0,123,79,184,207,52,114,72,122,168,219,20,98,193,145,183,131,26,5,128,30,64,0,95,63,147,148,
164,229,45,172,253,125,135,165,75,13,66,24,122,74,209,138,73,122,140,5,198,246,86,197,117,3,170,162,130,39,203,59,
195,35,99,75,158,227,193,160,110,74,42,114,147,81,142,214,73,227,41,80,167,42,181,157,163,20,219,124,73,109,60,86,
82,204,178,98,249,183,21,100,164,134,84,1,52,45,249,45,103,139,111,154,71,161,119,217,158,1,80,195,211,113,250,186,
159,175,245,62,77,184,109,215,84,205,243,156,108,42,61,85,124,248,46,37,31,54,222,205,155,231,71,182,189,151,66,125,
103,72,23,128,56,169,97,225,79,43,159,41,188,55,40,203,32,4,186,153,237,152,121,56,31,160,174,223,38,169,224,241,
41,114,181,31,59,223,43,9,227,185,44,230,150,186,77,77,116,108,125,143,176,193,209,254,21,224,89,120,215,72,205,51,
86,29,91,241,17,141,155,233,55,62,133,179,59,196,248,74,222,13,108,143,191,132,226,111,95,146,248,150,90,241,181,21,
167,91,95,251,23,209,235,119,125,71,171,189,202,233,143,164,233,11,220,131,125,130,166,58,119,106,199,130,207,217,138,170,
159,20,166,195,48,250,153,32,125,63,223,101,124,78,32,234,35,97,183,96,222,221,235,209,228,184,24,206,156,170,213,87,
190,165,115,227,27,230,238,167,17,135,198,210,192,224,106,56,58,126,116,156,93,157,222,197,171,137,107,183,57,234,114,212,
148,117,56,68,120,131,37,125,92,206,5,134,162,104,27,27,251,192,183,47,57,93,70,97,26,144,168,233,181,162,184,147,
186,62,137,185,26,184,92,86,14,56,232,77,212,155,213,167,40,40,203,86,212,173,193,235,119,59,68,174,2,61,91,145,
26,200,87,70,225,206,196,235,212,19,70,198,58,87,33,204,147,78,173,39,79,105,224,138,75,97,148,169,206,218,86,212,
115,106,177,188,38,136,145,87,138,209,196,70,250,76,128,159,64,185,92,170,120,74,213,126,132,27,245,29,14,51,116,57,
110,5,219,19,137,132,95,22,146,111,169,93,156,170,140,253,150,96,105,12,168,168,169,32,112,138,43,3,231,117,151,46,
25,46,46,91,82,93,47,184,243,184,173,243,119,63,65,61,10,146,168,255,0,150,63,25,88,242,216,190,117,161,175,5,
177,225,117,47,111,46,190,177,224,124,214,17,245,174,227,11,148,212,165,173,205,122,162,189,236,249,198,123,190,22,15,30,
244,105,225,100,215,243,213,154,94,204,26,93,167,146,172,172,101,83,238,202,56,41,247,191,222,181,18,124,165,196,174,226,
149,39,13,178,111,166,223,4,143,156,99,241,241,197,59,198,148,97,253,58,93,174,82,108,215,4,173,182,56,9,153,88,
235,115,88,52,114,33,59,25,217,41,6,215,178,214,226,115,41,215,177,183,13,91,218,69,138,211,42,73,157,158,31,27,
56,236,102,252,120,148,194,50,214,186,195,138,227,202,132,111,115,183,165,154,213,81,209,139,54,160,196,31,214,223,89,3,
187,101,166,116,21,142,199,13,154,79,78,247,59,240,98,130,58,86,181,175,46,185,189,215,93,60,61,229,118,143,103,134,
206,85,58,42,49,149,239,172,197,54,48,227,115,168,172,227,133,56,213,179,214,245,220,231,75,137,184,159,141,244,174,76,
112,232,233,171,231,18,124,38,23,214,234,27,141,150,197,70,199,14,121,134,150,211,90,73,218,123,202,219,24,51,131,87,
17,22,96,116,173,60,202,216,162,112,229,89,112,152,159,32,191,21,146,137,199,169,89,24,139,129,221,102,145,199,114,76,
174,166,223,117,108,205,110,81,39,92,90,119,14,39,208,150,145,150,157,43,107,49,185,241,242,30,146,178,73,154,101,82,
28,8,166,166,223,133,150,86,102,157,52,67,156,17,34,74,72,199,226,255,0,236,172,245,154,60,210,60,84,214,99,168,
169,210,134,47,68,130,108,120,171,99,23,43,112,141,103,181,44,52,198,179,218,150,47,132,39,172,60,147,68,120,86,71,
88,123,83,68,158,21,147,214,158,212,209,47,134,100,117,133,52,67,170,53,148,177,60,33,61,105,237,77,18,186,204,107,
237,75,23,78,228,235,219,98,165,139,225,1,127,122,182,35,168,87,89,75,24,248,70,84,185,91,24,57,149,46,89,88,
214,228,65,41,99,29,34,53,42,71,33,116,37,200,67,27,139,171,98,92,139,221,44,46,55,84,131,116,3,136,66,5,
0,191,96,75,2,85,3,143,20,1,1,22,8,8,40,2,2,80,161,65,112,150,23,23,66,220,158,105,98,220,93,66,
220,155,161,110,53,33,110,77,247,82,197,210,26,183,75,13,34,53,37,134,144,212,150,38,153,58,146,195,72,141,91,171,
97,164,78,165,44,93,34,53,37,137,164,78,173,210,197,210,26,188,169,98,233,19,169,44,93,49,171,117,44,93,50,67,
210,198,74,101,195,202,150,51,85,9,15,82,198,106,161,58,236,20,209,50,240,133,131,246,226,165,140,149,64,37,239,77,
18,170,196,245,157,234,104,153,42,165,131,211,68,203,194,150,18,88,41,162,108,85,108,139,9,183,227,101,142,137,177,87,
46,217,187,214,46,6,216,226,12,130,114,14,203,29,3,106,196,181,176,202,202,146,57,172,93,51,124,49,109,25,5,81,
60,214,62,12,228,44,99,124,37,252,41,214,227,244,172,124,26,54,172,108,172,75,106,79,106,142,153,156,113,108,183,133,
56,126,18,158,13,25,248,228,151,9,138,73,91,170,229,190,96,108,179,81,56,213,43,43,221,163,17,149,151,32,56,124,
229,158,139,56,210,175,27,217,62,211,19,166,7,98,120,240,221,102,162,113,229,93,61,70,7,184,182,215,60,119,186,205,
43,156,74,147,113,181,204,38,109,237,205,108,208,56,175,16,80,203,182,247,87,68,214,234,220,169,120,177,86,198,14,104,
161,112,237,89,36,105,148,174,84,149,77,109,149,84,192,133,72,44,132,59,89,91,8,247,231,49,195,76,230,222,6,30,
182,111,204,7,113,231,216,121,215,3,49,197,120,189,7,53,181,234,93,39,171,220,110,68,243,156,210,158,30,75,248,107,
206,159,244,173,171,215,179,214,125,180,74,3,64,0,14,225,201,120,39,27,159,173,163,85,69,89,1,47,18,79,145,87,
30,35,24,215,189,219,44,37,104,220,184,0,5,201,236,11,29,22,205,138,180,86,182,245,35,225,121,151,23,147,27,204,
149,53,206,39,67,157,162,38,159,193,96,216,15,219,231,95,65,192,97,86,26,132,105,175,95,73,248,255,0,117,153,228,
243,172,206,174,50,95,69,187,69,113,69,106,93,239,157,156,149,205,60,208,186,20,155,40,84,143,172,228,172,44,97,153,
94,57,158,192,39,171,61,115,143,48,223,193,30,139,159,58,241,185,190,35,195,87,113,91,35,171,215,194,126,149,222,243,
38,89,102,83,26,211,95,196,173,231,63,233,250,171,171,95,172,244,194,78,69,117,78,39,190,85,56,201,212,56,130,133,
211,62,127,210,70,52,231,190,159,4,137,251,48,9,167,3,229,31,138,15,144,111,231,94,143,33,194,89,75,16,248,117,
47,137,241,109,246,115,249,74,84,178,138,114,213,31,62,125,47,232,167,208,181,250,209,243,213,233,79,137,18,2,151,50,
72,179,110,94,26,209,114,120,1,205,70,101,20,219,178,218,125,163,43,97,44,193,50,227,41,158,7,132,202,122,218,131,
253,171,108,223,209,27,121,110,188,54,101,138,120,154,206,75,232,173,75,191,214,126,167,220,86,69,12,147,45,141,41,175,
226,207,206,159,79,4,127,218,181,116,220,234,57,221,139,134,185,207,77,58,156,69,68,150,59,172,220,110,97,26,182,218,
120,30,145,241,129,53,69,46,11,12,151,108,35,173,152,52,236,94,120,3,228,31,90,244,57,14,19,70,50,175,46,29,
75,160,248,206,251,25,242,173,86,150,83,74,90,161,231,78,220,167,177,122,151,188,233,116,127,132,10,76,6,76,82,70,
253,250,172,233,101,199,8,218,127,105,250,130,226,231,120,173,58,170,138,217,31,127,232,119,123,216,100,75,11,128,150,99,
81,121,245,117,46,104,39,255,0,39,216,143,94,37,35,138,233,52,110,125,71,194,91,105,38,75,171,163,98,120,91,158,
43,164,44,97,212,184,116,120,52,47,251,237,64,18,77,99,194,48,118,111,156,239,230,93,230,71,133,211,155,174,246,45,
75,167,244,62,83,190,158,123,44,46,26,25,85,39,231,84,243,167,205,21,177,127,185,235,124,203,156,241,89,107,17,24,
94,106,162,174,113,179,25,40,15,252,211,177,250,10,239,179,10,30,31,15,58,107,109,187,79,147,238,71,53,89,94,111,
135,197,203,232,169,36,255,0,165,234,125,140,251,100,174,210,242,219,141,138,240,81,87,71,235,74,210,209,147,70,61,71,
181,108,177,199,114,49,212,65,21,93,20,180,179,131,213,202,195,27,173,198,196,88,172,169,205,211,146,156,118,173,103,27,
25,135,167,139,161,83,15,87,232,205,56,190,134,172,203,179,68,49,182,56,154,27,27,0,107,90,57,0,44,7,161,99,
43,201,221,237,102,218,58,52,105,198,157,53,104,197,36,186,18,178,49,151,158,75,45,19,91,168,204,83,215,197,65,67,
81,95,63,239,84,236,50,56,118,246,15,57,176,89,194,131,171,56,211,142,215,168,211,137,204,169,229,248,122,184,202,223,
70,154,114,124,252,75,214,236,143,138,213,214,79,91,138,75,95,81,103,203,44,134,71,234,220,18,79,15,34,247,116,169,
70,157,53,78,59,18,177,249,55,29,152,85,198,226,231,139,173,174,115,147,147,191,59,247,112,31,88,202,83,226,21,57,
90,26,138,225,19,26,242,122,134,70,192,192,216,198,195,135,105,191,161,120,236,206,20,161,93,194,159,6,221,124,39,233,
29,195,226,113,216,140,166,21,241,150,73,191,49,36,163,104,45,92,28,110,246,59,221,103,37,215,232,158,197,85,100,234,
5,99,107,25,233,220,249,246,116,205,120,149,30,60,236,55,10,173,125,59,32,96,108,198,59,93,207,59,157,251,133,135,
165,122,92,171,45,165,86,143,133,173,27,183,179,160,248,166,248,27,182,199,224,243,23,129,203,171,56,70,9,41,90,215,
114,122,222,187,112,43,45,92,55,60,101,78,47,137,86,255,0,11,174,169,159,251,201,9,93,237,60,53,42,127,66,41,
122,143,148,227,51,188,195,27,254,38,188,231,211,38,254,38,153,237,11,113,213,220,170,164,38,232,1,64,2,21,22,6,
197,98,102,153,112,119,81,163,108,100,101,99,183,88,52,114,97,51,59,101,224,86,183,19,149,26,198,204,117,1,160,108,
73,186,213,40,92,236,41,98,84,108,108,138,146,219,11,240,90,188,25,207,88,182,181,21,117,85,193,0,237,218,170,167,
99,9,227,47,168,196,233,188,93,202,205,64,227,74,189,209,78,184,142,5,93,3,95,140,50,12,199,182,202,232,24,188,
71,57,141,210,187,181,100,162,104,149,102,80,201,183,122,203,68,212,234,234,29,97,178,104,143,10,200,47,239,75,24,186,
133,11,214,86,53,186,133,75,247,86,198,183,80,130,245,108,77,48,93,183,20,177,28,202,151,21,108,99,166,65,114,88,
193,204,130,237,213,177,139,145,5,202,216,142,69,117,37,140,116,134,165,108,77,33,171,101,44,52,134,165,73,164,69,208,
105,13,69,44,52,137,212,150,46,144,212,131,72,157,74,88,186,64,59,138,88,41,2,228,176,211,32,184,171,98,105,17,
116,49,210,23,86,195,72,121,210,196,185,23,75,18,228,93,83,27,132,1,0,64,74,2,16,19,178,2,80,13,187,84,
1,80,16,5,1,5,80,66,2,121,113,64,16,16,128,158,72,8,64,16,4,2,229,10,77,208,92,93,75,22,226,251,
37,133,200,186,164,184,4,160,38,232,46,20,45,194,88,4,176,184,66,220,37,133,199,52,176,185,55,42,11,139,161,116,
137,186,23,72,106,82,198,74,68,234,75,23,73,141,69,44,52,201,212,150,46,145,58,148,177,146,153,33,234,88,201,84,
45,172,219,138,88,203,194,13,106,88,203,194,22,15,82,198,74,161,118,190,202,52,109,141,75,22,15,239,88,216,216,170,
23,18,246,21,28,77,138,177,113,39,122,197,196,219,26,165,245,246,21,52,77,170,167,17,44,150,206,7,138,142,38,112,
173,103,114,36,115,137,36,11,217,34,145,141,89,201,182,205,119,184,236,182,164,112,106,72,196,36,0,239,107,119,172,244,
78,58,168,175,172,161,120,43,36,141,82,154,101,29,110,34,254,117,77,82,183,1,91,171,99,93,200,186,164,184,64,69,
208,196,132,49,37,11,98,88,210,247,134,142,36,216,35,118,214,101,8,57,73,69,31,91,201,216,61,62,15,129,117,221,
116,83,207,87,103,186,72,183,104,104,224,208,121,239,125,251,87,140,205,113,82,196,85,209,181,148,120,253,231,233,125,193,
100,20,114,124,191,195,105,169,212,173,102,220,117,171,45,145,79,135,93,219,123,27,230,71,124,202,47,178,235,84,79,105,
42,232,163,165,178,207,68,208,235,88,242,249,211,31,247,187,4,52,52,242,17,87,86,219,108,119,100,124,207,159,128,243,
174,215,41,193,120,106,190,18,75,205,143,107,253,15,159,239,131,186,111,39,96,30,14,140,173,86,178,224,250,176,225,127,
238,216,185,174,207,150,147,119,94,235,215,31,157,219,187,27,160,36,33,77,220,38,133,248,150,55,75,64,206,51,72,24,
79,96,230,125,23,90,49,53,149,26,82,168,248,17,218,228,153,108,243,44,125,28,28,62,188,146,245,112,191,82,185,246,
176,246,112,96,13,96,217,173,28,0,27,1,232,94,9,167,194,126,179,83,142,200,43,37,169,116,45,75,176,130,237,246,
85,35,25,72,117,204,133,174,150,103,90,40,218,100,121,254,200,23,63,82,104,57,59,71,107,47,140,194,140,101,86,171,
243,98,155,125,9,93,246,35,226,56,157,115,241,44,94,166,186,65,103,79,35,164,183,27,92,236,23,190,195,209,84,105,
198,154,224,86,63,36,102,249,140,179,44,101,92,100,246,206,78,93,111,103,169,26,160,45,199,92,145,96,22,38,196,143,
113,146,50,211,165,149,152,237,100,118,137,134,244,204,112,248,238,31,135,228,28,187,79,145,116,25,190,96,162,158,30,15,
91,219,205,205,235,62,181,189,222,228,165,94,113,205,177,81,243,34,252,196,254,179,229,116,71,131,141,244,30,242,229,166,
203,207,90,231,217,180,180,73,19,111,186,142,6,62,21,54,69,109,101,46,21,130,79,139,212,144,91,16,241,91,127,140,
238,64,119,146,173,26,83,175,85,80,135,9,51,12,126,31,41,192,84,204,241,14,234,27,23,27,224,93,45,245,109,62,
55,79,21,86,63,153,67,13,186,234,185,139,156,64,217,183,55,39,200,5,215,183,156,161,133,161,126,8,163,242,230,22,
134,35,63,205,20,62,189,105,221,243,93,221,190,132,174,125,142,157,241,195,79,29,60,13,211,12,76,17,177,189,141,2,
193,120,137,167,41,57,75,107,63,81,225,165,10,52,163,66,146,180,34,148,82,230,90,145,125,96,238,177,72,219,225,46,
12,209,67,12,149,53,14,211,12,44,50,72,123,0,221,93,23,54,161,29,175,80,240,244,232,66,120,138,206,208,130,114,
151,66,62,45,140,226,115,99,56,229,78,33,53,195,165,125,192,63,130,222,67,204,23,186,194,225,227,135,165,26,81,224,
63,41,110,131,56,171,156,99,234,227,170,237,155,213,204,184,23,169,26,28,14,235,144,116,203,81,246,124,189,136,251,233,
149,232,171,9,187,244,117,82,126,123,54,62,145,99,231,94,27,29,67,192,215,156,56,54,174,134,126,171,220,182,107,229,
76,167,15,138,127,74,218,50,254,168,234,125,106,207,214,116,203,236,184,169,92,239,37,82,197,29,38,220,86,90,38,183,
84,130,251,165,136,230,84,184,112,191,122,88,197,201,108,60,143,72,88,145,131,11,165,194,34,36,58,127,221,18,254,104,
54,104,244,220,174,239,35,195,233,84,149,119,193,169,124,79,153,111,165,155,248,12,37,28,178,155,215,83,207,151,66,213,
21,215,119,212,120,92,46,134,92,83,23,167,161,138,250,230,120,109,251,7,51,230,23,43,208,98,43,42,20,229,81,240,
31,31,201,178,218,153,166,54,150,14,150,217,180,186,23,11,245,43,179,237,80,54,56,96,142,158,22,233,138,38,134,48,
118,52,11,5,224,230,220,155,148,182,189,103,234,250,17,133,26,113,163,73,90,17,73,46,133,169,25,78,227,101,138,55,
233,92,210,196,241,54,224,248,77,70,37,32,184,133,183,99,126,83,206,205,30,159,169,111,195,225,252,98,162,164,184,125,
220,39,89,155,231,17,202,48,117,113,211,250,139,82,227,147,213,21,215,173,243,35,226,242,205,45,76,242,77,51,139,228,
145,197,239,115,184,146,77,201,94,234,49,80,138,140,118,35,242,134,34,180,241,53,101,90,171,188,164,219,111,141,189,108,
196,24,231,59,75,70,163,216,55,89,182,150,182,106,140,37,39,104,171,155,208,96,120,205,73,181,62,23,89,39,230,194,
239,98,227,207,23,66,31,74,105,122,206,223,13,185,220,211,18,237,71,13,57,116,69,247,29,24,178,78,101,150,196,225,
166,32,69,239,44,140,103,214,87,26,89,190,22,63,94,253,9,179,188,163,189,230,127,83,91,195,232,255,0,84,162,189,
236,204,50,38,57,248,102,146,63,45,64,63,85,214,183,156,225,248,47,212,114,163,189,182,110,254,150,130,233,154,248,92,
212,155,2,134,149,230,58,172,103,15,107,198,206,100,122,228,112,238,176,106,223,12,100,170,43,194,155,236,95,19,169,196,
110,110,150,18,90,56,156,101,52,214,212,180,228,215,169,71,226,142,76,176,134,61,193,132,185,160,216,58,214,191,125,151,
50,50,109,107,60,229,90,113,140,218,131,186,224,118,181,253,70,33,117,145,169,92,179,74,134,105,151,7,189,98,205,177,
101,218,77,237,186,141,27,99,38,245,25,154,123,54,90,217,202,139,226,50,25,9,88,232,155,157,66,186,213,177,135,132,
35,94,220,85,177,139,168,85,207,223,138,169,24,202,161,82,242,173,141,78,100,107,217,44,79,8,53,43,98,105,145,168,
171,99,23,54,87,82,88,199,76,130,226,173,140,92,200,213,178,182,49,210,1,219,165,130,144,46,75,13,34,53,27,37,
140,116,136,37,82,57,21,186,24,182,21,177,46,46,150,37,194,88,92,95,100,176,185,23,217,44,75,128,85,23,23,65,
114,110,161,72,186,164,184,190,202,11,146,10,88,169,139,160,185,10,146,225,8,77,246,66,220,139,160,8,64,120,32,8,
2,2,108,80,3,222,128,32,27,221,1,60,144,11,246,168,208,37,80,69,185,160,27,168,7,149,80,70,252,194,1,100,
2,200,5,130,0,128,115,64,8,64,44,128,132,1,0,182,200,2,0,128,32,28,144,4,1,0,66,139,247,160,8,64,
128,33,66,0,130,228,242,66,143,34,150,23,28,212,45,199,52,45,201,213,216,133,184,186,11,150,186,88,201,50,65,80,
201,50,110,161,158,145,55,82,197,210,44,28,165,140,212,139,7,41,99,53,34,117,41,99,53,34,193,219,168,209,178,51,
50,7,236,177,177,185,84,39,173,0,166,137,124,53,153,112,214,58,238,115,65,3,151,11,172,110,214,195,101,163,45,109,
24,12,12,46,216,184,125,43,98,155,71,17,225,226,222,171,152,157,11,128,189,182,237,11,37,52,113,229,135,146,87,40,
65,60,22,87,53,56,178,165,133,91,152,56,50,52,27,29,142,202,221,24,248,54,0,238,41,112,162,52,236,151,26,36,
105,86,230,58,34,219,89,5,141,204,39,14,147,20,198,169,232,35,216,202,240,9,249,45,230,124,194,235,70,38,186,161,
74,85,31,1,217,228,185,93,76,211,29,75,7,79,235,187,62,101,194,253,74,231,217,153,213,50,22,199,11,116,198,192,
24,198,141,172,208,44,23,134,119,110,242,218,126,170,167,224,225,77,66,146,180,82,73,46,36,181,33,125,184,162,49,114,
3,65,36,200,224,198,52,23,61,231,131,90,5,201,85,223,131,105,20,162,238,230,237,20,155,111,137,45,109,159,29,204,
24,169,198,51,5,69,112,26,99,113,211,19,126,75,6,205,30,133,237,176,88,111,23,163,26,124,60,61,60,39,229,253,
212,103,47,56,204,106,98,237,104,183,104,174,40,173,81,236,214,249,206,96,11,150,116,8,157,150,38,86,8,44,122,238,
143,169,132,153,130,162,177,193,164,83,83,184,139,241,14,113,13,22,244,149,211,103,117,45,70,48,95,89,251,181,159,76,
222,187,8,170,102,85,113,82,217,74,14,221,50,180,85,186,217,244,16,109,201,121,171,31,109,82,177,61,101,182,186,104,
220,190,18,199,59,49,73,43,114,126,39,36,55,212,32,211,183,32,92,1,250,23,39,3,20,241,52,212,184,254,7,69,
186,154,149,35,146,99,39,75,110,133,189,77,164,251,15,144,17,227,47,108,143,204,50,90,199,37,10,145,236,114,206,74,
158,191,70,33,139,70,248,104,254,51,34,59,62,127,99,123,249,242,237,93,46,97,154,198,141,233,209,119,151,98,253,127,
108,250,118,227,247,1,91,49,113,198,102,17,113,161,181,45,146,159,71,20,120,223,15,7,25,244,112,11,88,24,214,134,
181,160,53,173,104,176,104,28,0,29,139,203,189,110,236,251,188,99,224,224,161,21,100,149,146,91,18,91,18,230,40,237,
238,74,171,81,162,105,152,186,167,186,64,214,17,218,73,54,0,115,37,108,211,178,214,105,141,41,78,90,49,255,0,194,
225,108,249,198,114,204,163,23,174,101,13,19,191,112,83,27,50,220,36,119,55,251,63,221,122,124,171,1,226,240,117,42,
125,57,118,46,35,225,91,191,221,106,205,241,17,194,97,31,246,122,91,63,154,92,50,248,46,109,124,39,91,32,225,86,
164,169,198,101,22,115,239,79,9,61,156,94,225,244,15,74,225,231,88,159,58,52,23,6,183,240,61,46,246,25,34,141,
26,185,164,245,55,230,67,223,55,238,93,103,175,184,109,236,23,73,180,250,125,244,118,17,171,197,185,42,216,199,78,202,
237,158,103,62,98,222,7,130,195,130,198,235,77,83,247,217,237,196,48,31,21,190,115,245,46,215,38,195,120,74,174,187,
217,29,75,167,132,240,59,229,231,158,39,128,167,149,83,126,125,95,58,124,209,95,69,122,222,191,81,243,115,123,175,82,
124,25,176,56,161,15,121,209,238,39,164,214,97,15,127,199,30,17,16,254,211,118,112,244,111,230,94,119,60,195,223,66,
178,224,212,253,123,15,178,111,89,155,219,195,229,147,127,73,105,199,166,58,164,189,107,95,168,246,133,231,138,232,146,62,
172,231,114,53,108,169,134,149,136,47,189,238,120,171,99,25,84,185,104,29,25,168,47,153,218,98,96,50,72,238,65,163,
114,177,154,118,178,218,245,35,110,26,80,117,28,170,187,66,41,202,79,137,45,103,200,113,220,85,248,214,96,169,196,36,
22,18,59,196,111,201,104,217,163,208,189,174,15,14,176,244,99,77,112,123,248,79,204,123,164,206,103,156,230,53,113,178,
213,164,245,46,40,173,73,117,30,163,32,225,253,91,42,113,137,91,191,240,120,73,237,226,243,232,176,243,174,159,58,175,
119,26,11,165,252,15,162,111,99,149,248,56,213,205,42,47,228,135,190,79,212,172,189,103,184,97,54,6,198,203,161,104,
250,228,30,171,153,3,136,221,96,209,177,77,163,79,21,195,40,113,152,33,130,185,213,6,24,156,94,97,137,193,129,238,
224,9,54,39,109,246,239,91,240,216,138,152,102,229,78,215,124,47,89,212,103,121,54,27,57,133,58,88,185,75,66,45,
189,24,180,147,124,13,187,55,169,108,92,230,189,62,1,128,82,16,97,193,169,73,181,181,76,12,164,252,227,107,249,150,
218,152,236,77,77,181,31,171,87,184,225,225,55,45,146,225,53,211,194,197,190,57,94,127,137,219,176,233,182,70,196,193,
28,16,197,11,71,1,20,109,96,30,128,184,142,46,78,242,119,233,108,244,16,168,168,199,66,140,84,82,228,197,47,114,
48,72,249,28,235,189,238,119,149,215,91,34,146,216,141,21,42,78,110,242,147,126,178,173,126,147,192,121,213,106,230,184,
206,219,73,169,52,78,164,46,174,148,54,16,55,213,43,152,223,160,139,169,77,84,82,181,53,175,161,51,28,99,194,74,
147,150,50,86,135,60,156,87,99,87,237,60,213,101,118,82,163,107,166,247,129,213,67,137,148,83,59,73,239,212,242,187,
90,84,113,181,60,223,11,110,107,175,114,60,54,59,49,220,206,13,58,171,2,234,46,87,131,149,186,116,166,215,196,225,
75,155,176,198,221,180,89,71,9,140,114,51,179,172,62,94,65,118,17,203,42,191,239,43,201,244,106,60,117,109,220,96,
33,117,132,202,168,197,127,50,210,127,4,115,229,204,88,140,166,244,240,209,82,142,202,106,72,217,244,218,235,149,28,13,
40,253,38,223,76,155,248,157,37,109,213,99,234,59,209,133,58,107,249,41,66,61,182,111,180,229,200,234,137,159,174,103,
189,231,180,174,92,84,98,173,19,207,85,149,122,210,211,170,219,101,153,19,175,187,73,88,185,27,41,208,147,218,140,161,
161,183,22,88,94,231,37,65,70,232,139,129,197,83,29,36,65,118,234,216,197,200,169,59,43,99,6,202,146,85,177,173,
200,141,73,98,105,17,126,42,152,220,92,217,9,164,69,213,177,46,69,210,196,210,34,247,84,151,32,157,208,198,226,232,
75,144,132,184,65,113,186,164,184,64,46,169,8,64,16,130,200,81,100,32,224,128,32,33,1,40,8,64,79,36,1,0,
221,0,226,128,32,28,208,11,32,8,9,217,0,226,128,115,64,45,201,0,178,0,16,14,6,200,9,64,16,22,238,64,
65,80,5,64,242,132,4,88,160,8,0,27,32,22,8,5,182,64,45,178,1,205,1,30,84,1,0,226,56,160,22,239,
64,66,0,128,155,32,22,217,1,8,9,178,2,16,4,3,146,0,128,32,8,0,239,66,143,58,0,128,145,229,64,20,
177,66,88,92,37,139,114,84,45,201,186,22,226,232,91,150,186,150,50,76,155,169,99,53,34,111,101,44,101,165,98,67,
182,75,25,41,106,44,28,20,177,146,145,96,118,80,218,164,91,101,12,174,140,145,190,192,44,36,142,69,58,150,44,226,
56,253,74,35,57,52,84,139,223,135,161,100,141,82,87,48,150,144,72,89,220,227,56,181,168,139,155,110,80,151,118,32,
151,22,218,230,221,138,152,185,59,88,130,31,222,174,163,6,164,69,138,92,154,36,114,178,92,141,16,70,202,220,193,196,
246,249,11,15,209,5,78,42,230,29,79,251,196,39,176,113,121,250,135,165,116,25,213,123,184,209,92,26,223,195,188,250,
238,246,121,86,133,58,185,148,150,183,230,71,163,108,223,186,61,103,176,15,46,119,208,23,73,101,99,233,234,163,108,171,
222,111,181,236,59,21,72,215,82,163,191,50,60,246,115,197,93,67,150,219,66,199,90,106,227,227,118,182,33,237,63,81,
93,158,83,134,240,181,252,35,217,31,127,232,120,157,240,51,167,129,202,214,14,15,207,175,183,154,11,243,61,93,9,159,
52,94,168,248,27,44,2,140,206,40,190,149,141,205,138,36,89,46,52,79,99,209,219,155,239,134,35,13,198,183,83,135,
53,188,200,107,193,63,66,233,51,196,244,33,46,11,251,209,245,45,234,231,31,25,197,82,191,156,224,154,92,122,50,77,
246,30,234,226,220,87,159,62,186,228,64,109,205,238,151,177,20,110,203,6,52,177,241,202,198,189,143,105,99,152,238,14,
105,216,130,163,110,247,91,81,182,48,140,163,40,84,87,140,147,77,61,141,61,77,62,147,205,77,209,197,5,76,250,233,
49,9,233,163,38,253,92,140,18,91,200,110,62,149,218,195,62,169,5,105,197,55,212,124,255,0,17,189,62,15,19,83,
75,11,94,84,227,196,210,149,186,29,215,106,59,152,78,72,192,176,151,182,113,11,234,234,27,194,74,155,56,52,246,134,
141,189,55,92,28,78,113,94,186,209,250,43,155,188,245,153,38,247,25,78,87,37,86,81,117,102,184,103,107,46,117,21,
171,174,231,160,209,115,114,110,79,18,87,88,217,238,85,34,146,194,3,73,86,51,53,86,162,148,91,53,4,111,121,208,
198,146,227,201,111,210,75,91,58,229,74,83,122,49,90,207,13,156,243,75,27,20,152,30,21,48,120,59,85,84,51,240,
191,176,211,217,218,87,127,149,101,205,181,136,172,186,23,197,159,31,221,254,236,225,24,79,40,203,103,117,178,164,215,15,
242,69,241,46,23,195,176,240,180,208,75,85,87,29,60,45,213,36,143,12,104,237,39,96,189,13,73,168,69,202,91,17,
241,252,46,30,166,42,180,40,210,87,148,154,75,165,234,62,195,67,3,40,48,248,48,248,44,89,4,98,54,158,211,196,
187,206,119,94,34,180,221,89,186,146,218,221,255,0,67,245,14,95,133,142,3,13,79,5,71,101,56,168,174,126,23,47,
91,187,54,29,227,63,67,111,183,138,22,165,171,105,205,147,187,178,49,25,98,166,38,166,165,224,83,66,211,44,142,229,
164,127,238,203,98,140,167,230,71,107,212,142,59,175,79,13,124,70,33,255,0,14,11,74,79,153,119,236,92,108,249,38,
49,137,205,140,99,85,24,132,231,198,149,247,13,249,45,228,60,193,123,60,46,30,56,122,81,165,30,3,243,70,125,156,
85,205,241,213,113,181,118,205,222,220,75,129,122,145,162,56,174,65,212,34,74,133,55,48,154,247,225,152,213,53,123,9,
188,82,7,17,218,222,99,206,46,180,98,104,170,212,165,77,240,163,181,200,243,57,229,152,234,88,200,125,70,159,74,225,
94,181,116,125,122,71,179,93,226,58,163,112,14,97,28,218,69,193,250,87,138,138,124,59,79,211,149,167,11,222,155,188,
94,181,206,158,180,250,140,101,251,217,101,162,104,117,0,37,227,96,174,194,69,185,236,56,89,194,189,216,126,90,240,54,
60,137,235,157,99,110,81,183,143,164,237,233,93,134,87,71,195,87,211,123,35,239,103,143,221,230,104,242,252,171,197,162,
237,58,238,223,236,142,222,183,171,172,243,25,111,11,203,248,140,241,67,136,226,19,178,166,71,104,101,59,99,210,215,18,
118,241,247,250,130,237,177,248,140,77,20,229,74,43,69,112,254,154,143,159,238,75,39,201,115,26,144,165,142,175,37,86,
78,202,9,89,54,246,121,254,119,185,31,80,167,165,163,160,163,142,138,138,17,28,16,141,45,28,121,220,155,158,100,175,
37,82,164,234,201,212,168,245,179,244,46,23,5,133,192,80,142,19,9,11,66,26,151,15,59,119,124,45,240,151,115,137,
59,147,193,98,145,106,73,182,98,115,237,193,102,145,165,200,128,242,119,22,85,163,5,59,148,113,237,250,214,73,26,230,
223,9,80,235,155,0,79,112,221,86,140,35,43,234,90,204,142,142,70,179,92,140,49,183,229,72,224,193,233,54,88,38,
155,178,215,218,111,149,41,198,58,85,22,138,227,109,69,117,187,28,106,252,103,12,165,97,30,251,225,209,201,204,120,213,
4,121,155,183,210,185,244,112,149,166,254,132,173,234,143,188,242,249,158,232,50,252,44,109,227,84,163,47,247,84,125,81,
178,191,75,60,229,78,110,110,162,35,197,49,23,237,252,222,40,233,135,146,254,51,172,187,58,121,95,28,35,235,110,93,
200,240,184,189,221,69,54,169,226,106,191,232,140,41,46,191,62,86,245,158,111,17,196,252,62,64,242,39,184,226,102,157,
210,184,249,202,237,40,97,252,18,182,175,82,72,240,121,182,110,243,9,41,53,46,153,77,205,245,191,130,52,118,189,215,
32,233,209,149,175,176,228,176,104,228,198,118,50,9,141,183,88,104,155,213,115,40,144,150,95,154,197,196,228,70,171,177,
87,19,166,251,170,140,39,43,162,156,183,43,35,81,7,177,12,100,86,234,216,193,200,130,121,170,96,217,23,84,198,228,
93,82,92,139,161,46,46,132,108,132,37,200,66,92,42,46,74,88,92,132,32,64,15,149,82,16,132,8,2,0,128,32,
22,217,0,66,128,132,8,5,144,11,40,5,149,1,0,228,128,32,36,32,22,237,64,57,160,28,144,11,118,160,8,9,
64,16,17,109,208,18,128,89,0,64,16,22,64,57,160,8,8,40,2,0,128,108,128,114,178,2,16,4,1,64,66,160,
112,64,10,2,121,32,32,221,0,178,1,191,106,1,110,40,5,144,4,2,254,100,40,178,16,14,8,6,252,144,4,2,
197,64,47,190,234,129,229,64,45,218,128,132,4,161,64,64,74,20,3,186,130,224,221,0,80,183,0,161,146,101,129,221,
10,153,55,82,198,87,185,32,236,161,146,98,232,91,150,14,217,75,27,20,137,214,84,177,84,217,109,69,75,25,41,51,
35,30,120,93,98,209,190,19,123,12,205,112,28,214,13,28,184,205,34,238,55,220,21,138,54,55,125,105,152,203,111,177,
110,227,152,230,178,189,141,46,23,212,209,87,48,23,112,0,114,1,84,204,101,4,222,165,168,142,172,142,68,43,164,99,
224,153,83,25,230,54,85,72,215,42,76,175,86,126,74,186,70,191,4,248,138,50,57,102,169,142,8,155,170,71,184,49,
173,28,201,54,11,39,37,20,228,246,35,84,104,212,173,82,52,105,171,202,77,36,184,219,212,143,173,210,197,13,38,27,
30,27,79,251,205,27,4,111,125,172,11,134,238,61,251,146,188,101,89,74,165,71,86,91,101,175,213,192,126,152,193,81,
165,131,194,199,1,71,232,81,90,45,236,78,91,100,249,245,220,202,239,16,90,251,142,213,130,214,111,151,153,210,24,46,
240,46,26,55,37,199,128,3,114,124,200,245,25,83,90,82,73,187,46,23,196,150,182,253,72,249,102,101,197,206,53,152,
170,43,26,79,83,125,16,131,201,131,97,237,243,175,95,151,225,124,90,132,97,195,181,244,159,157,55,93,158,188,235,51,
171,138,95,67,100,121,162,181,46,189,190,179,144,2,230,30,105,35,43,91,181,214,45,155,227,18,225,187,172,110,109,81,
5,167,73,216,162,100,112,118,50,225,88,149,70,17,139,193,136,83,216,190,39,95,73,224,225,192,131,229,11,12,78,30,
56,138,110,156,182,51,149,146,230,213,178,140,109,60,109,15,165,7,179,141,112,167,204,214,163,235,20,117,16,226,20,17,
215,81,188,190,158,78,27,238,195,205,174,236,33,120,218,180,229,70,110,156,246,175,221,207,210,88,12,85,28,195,15,28,
102,21,222,156,182,113,167,195,23,196,215,110,212,108,198,30,78,236,32,29,150,185,88,230,211,82,150,212,110,67,11,156,
86,137,74,199,103,70,131,102,244,113,104,230,184,242,149,206,222,141,37,3,62,134,150,110,181,221,156,181,20,214,179,93,
242,199,29,193,33,160,27,92,149,181,65,179,141,58,240,133,238,237,99,27,234,105,197,27,234,100,168,138,40,25,241,165,
144,233,104,243,243,89,70,156,180,148,18,187,124,7,26,182,46,140,104,75,17,57,168,211,142,217,55,100,189,111,105,243,
140,211,158,197,68,82,97,152,9,123,32,119,139,45,89,26,95,32,236,111,96,250,124,139,212,101,217,54,131,85,113,27,
120,23,2,233,231,62,19,187,45,242,124,102,18,192,100,237,170,111,84,167,178,82,230,92,81,237,124,199,132,14,228,66,
244,54,62,59,123,158,139,43,190,147,13,154,124,126,181,154,217,74,221,48,199,123,117,146,184,108,60,194,228,246,46,179,
49,83,172,150,26,155,215,45,188,201,30,235,113,149,48,217,108,234,103,88,181,120,210,86,130,229,84,150,197,234,87,109,
240,106,225,177,239,169,170,29,69,149,97,175,196,106,27,215,58,49,51,159,46,192,57,230,237,30,65,113,183,114,243,179,
135,132,196,58,116,214,171,219,87,49,246,108,54,34,88,60,154,24,188,117,79,61,197,73,185,106,73,205,221,46,133,117,
101,204,106,99,120,181,46,13,12,20,115,85,105,154,160,0,100,177,113,142,63,194,125,135,50,46,7,150,252,150,236,38,
26,120,150,234,70,58,151,107,224,94,174,19,172,221,30,117,134,201,169,211,194,85,171,105,212,181,222,215,24,112,202,203,
93,228,174,163,206,239,192,112,179,190,63,28,177,179,6,162,187,99,1,175,156,218,215,54,187,89,230,231,223,228,93,134,
81,130,113,110,189,77,186,237,241,126,191,113,228,55,198,221,68,42,197,101,88,77,81,90,46,125,87,140,63,218,181,191,
230,232,60,55,18,189,1,242,29,165,195,110,177,108,217,24,19,165,75,153,104,21,34,220,85,48,106,199,209,50,126,61,
67,89,65,14,21,136,212,182,10,152,109,28,79,144,216,74,203,236,47,242,135,15,66,243,57,166,14,165,57,186,212,149,
211,214,249,159,113,247,45,193,238,155,7,139,195,211,203,177,213,20,42,67,84,91,118,82,141,245,43,242,150,197,125,170,
198,222,31,152,176,202,154,185,40,170,229,240,74,184,228,115,45,32,210,199,216,216,88,242,61,197,105,175,129,171,8,170,
144,87,139,94,180,118,57,86,234,242,252,77,105,97,49,51,240,117,99,38,181,234,139,179,178,179,224,124,207,135,99,58,
180,213,212,18,226,210,225,236,145,230,104,137,18,120,132,54,59,11,238,123,249,121,10,226,84,163,82,52,213,87,177,236,
231,61,22,19,50,193,213,198,207,3,6,244,227,125,45,78,209,178,190,183,206,182,112,59,51,230,25,143,24,118,51,152,
102,171,97,34,22,253,238,22,246,48,112,244,241,243,175,87,128,194,172,61,21,14,29,175,165,159,159,119,91,158,188,231,
49,158,37,125,5,230,193,113,69,108,235,218,249,217,165,67,87,81,135,226,80,86,193,167,173,133,225,237,212,46,46,59,
87,34,181,40,214,131,167,45,140,234,50,220,125,108,191,21,79,23,70,218,80,105,171,235,90,184,207,172,229,252,84,99,
120,68,85,82,248,60,117,46,46,14,130,55,238,67,79,16,210,111,101,227,177,216,111,22,168,224,174,227,171,95,73,250,
87,114,217,218,206,240,80,196,84,209,141,87,165,120,167,197,194,147,119,177,210,210,120,155,146,87,17,179,190,240,109,237,
49,84,129,4,70,89,228,138,158,48,46,95,59,195,5,187,119,89,211,243,157,162,174,249,181,156,108,84,124,4,29,74,
210,80,138,225,147,81,93,167,22,167,54,101,218,43,181,216,131,234,157,242,105,35,46,31,57,214,31,90,231,211,203,49,
53,53,168,219,165,252,17,228,241,155,183,200,240,87,140,171,186,143,138,156,111,247,165,101,213,115,133,89,210,24,212,70,
29,132,198,5,182,125,76,133,231,208,44,23,97,75,35,244,179,234,212,121,12,118,250,122,218,193,97,82,231,155,114,125,
74,203,222,113,170,179,174,99,169,187,70,32,234,118,31,192,167,96,140,125,2,235,157,79,41,194,195,94,141,223,62,179,
202,227,55,193,207,113,55,74,190,132,95,4,18,138,236,87,237,56,149,21,117,85,114,153,106,170,37,157,231,139,165,121,
113,250,87,58,20,161,77,90,10,203,152,242,152,172,118,35,23,63,9,136,168,231,46,57,54,253,230,43,223,110,75,97,
197,185,8,2,2,194,234,25,18,46,79,5,12,213,217,153,145,184,139,155,15,41,88,57,35,147,78,155,102,86,248,173,
216,172,30,179,147,31,53,109,42,73,7,138,201,26,228,249,202,23,118,42,145,170,83,226,42,74,182,53,185,17,168,217,
91,24,233,21,186,166,45,139,161,46,66,18,227,146,11,132,32,84,129,0,84,16,128,32,10,1,101,72,16,4,2,197,
9,114,57,32,36,160,22,239,64,16,4,0,32,8,2,1,223,245,160,28,144,0,128,121,144,19,205,0,64,16,11,27,
93,0,239,64,16,19,201,1,8,2,128,145,197,80,7,4,1,0,223,177,1,40,9,244,160,32,247,93,0,178,2,14,
229,0,243,32,28,120,160,29,200,8,238,64,78,232,8,64,16,14,72,2,1,107,132,3,185,0,64,44,128,32,28,208,
4,2,219,32,8,5,183,64,54,236,64,16,14,72,81,228,66,4,2,198,200,8,32,243,64,55,64,77,183,66,147,101,
10,45,201,0,176,186,1,100,2,202,21,18,1,67,36,72,27,40,100,144,178,25,36,88,13,212,50,72,144,20,185,154,
139,46,27,114,177,108,219,24,220,157,36,165,204,148,11,53,132,141,130,197,179,100,96,204,128,30,107,27,155,146,102,102,
52,146,176,108,229,83,131,102,203,99,105,96,5,187,139,238,74,212,229,102,115,161,69,74,58,209,99,13,218,1,105,183,
149,69,51,57,97,213,182,20,52,197,164,155,92,114,89,120,67,83,194,53,172,26,115,164,89,165,52,195,194,190,35,4,
209,104,143,87,51,176,89,194,87,103,23,17,75,66,55,58,121,90,10,120,49,25,113,154,249,4,84,244,77,26,94,69,
237,43,188,86,237,206,219,159,50,226,230,51,148,160,168,83,87,148,189,203,111,113,223,238,51,15,66,134,38,121,174,50,
90,52,232,45,79,111,159,45,81,213,195,109,114,245,30,254,142,170,26,156,46,26,134,68,225,11,193,123,122,206,46,104,
62,41,62,91,93,121,202,180,229,78,163,139,122,215,191,135,168,251,70,3,25,75,21,131,133,104,197,232,73,93,95,107,
138,122,155,254,171,94,198,190,41,93,14,29,66,37,153,241,182,162,103,104,133,178,58,192,188,243,113,228,209,196,250,57,
173,184,106,50,173,43,37,169,109,232,239,124,7,3,59,204,169,101,216,117,58,146,74,164,221,162,155,178,210,124,45,240,
70,59,100,253,91,89,230,51,94,98,52,144,191,5,162,144,200,29,78,198,73,80,70,238,213,185,242,92,125,107,181,203,
112,62,17,170,245,21,181,187,46,131,192,110,215,117,111,7,9,101,56,73,105,94,156,84,167,194,244,181,190,139,173,189,
39,131,189,202,244,71,199,54,153,25,25,36,5,132,153,186,157,59,187,27,109,132,219,130,210,228,118,113,161,168,176,136,
242,10,105,25,170,44,58,35,213,240,69,45,98,116,158,137,160,235,135,112,92,132,116,211,77,51,161,131,227,184,150,11,
84,101,162,151,197,118,210,68,241,118,72,59,199,237,226,184,248,172,29,44,76,109,81,116,62,20,119,89,14,232,177,217,
37,103,87,9,45,79,233,69,235,140,151,58,247,61,171,129,159,66,194,243,198,11,95,0,142,173,238,195,42,56,93,237,
50,71,233,226,60,235,205,98,50,122,244,157,233,249,235,169,159,108,201,183,198,202,241,212,212,49,79,197,234,115,173,40,
117,237,94,190,179,208,182,186,138,104,152,105,113,76,62,70,184,17,113,56,4,246,216,46,177,209,169,22,212,225,37,234,
61,204,51,28,37,104,197,225,241,52,228,159,243,175,118,211,120,84,211,70,192,249,43,41,154,7,55,202,0,31,74,227,
186,115,110,202,47,168,237,150,43,15,77,41,206,180,21,184,228,151,196,231,215,102,172,2,133,247,159,25,166,58,110,29,
28,63,124,113,62,101,201,163,150,226,106,173,84,223,175,81,210,230,91,180,201,112,50,189,92,92,53,94,234,62,115,236,
190,195,201,98,253,33,208,190,82,112,204,57,211,188,11,9,106,141,152,59,195,7,237,93,214,23,35,168,151,241,103,101,
196,182,245,159,52,207,119,211,194,74,109,229,248,125,57,114,170,125,30,149,5,183,214,207,23,137,227,184,174,47,63,89,
95,86,249,64,248,177,240,99,60,141,27,5,222,225,176,116,176,234,212,163,111,127,89,242,140,235,116,89,134,115,61,60,
117,87,36,182,45,145,93,17,90,151,188,231,113,43,146,116,182,185,58,20,185,116,14,214,94,160,126,49,142,81,225,242,
201,106,88,220,101,147,81,179,88,193,187,201,244,1,232,92,28,117,101,135,165,42,145,94,115,212,186,120,15,85,185,108,
186,121,190,97,67,5,86,95,194,139,114,149,246,70,43,92,159,174,201,95,160,223,205,217,147,223,108,89,144,210,11,225,
244,207,187,27,192,74,71,225,30,238,67,187,202,184,249,102,3,197,233,183,63,166,251,57,187,206,231,119,59,174,242,190,
54,52,240,223,225,233,189,75,102,147,92,47,155,130,60,75,164,243,245,184,149,93,126,45,38,35,82,253,83,61,250,141,
198,194,220,0,29,131,133,151,99,70,132,41,83,84,161,177,30,47,48,205,177,56,252,100,177,216,135,121,201,223,155,86,
196,151,18,216,151,17,173,44,146,79,51,229,149,197,207,123,139,156,227,204,158,43,108,98,162,146,91,17,193,173,86,165,
105,202,165,71,121,55,118,249,217,120,163,46,228,164,165,99,101,42,77,155,45,132,216,108,181,57,156,248,225,216,116,39,
144,69,33,42,12,193,36,100,14,11,56,200,226,85,164,210,48,144,86,203,156,70,153,46,47,123,203,222,242,231,30,36,
155,146,162,178,86,70,83,148,166,220,166,238,217,210,162,198,170,169,37,170,145,243,75,35,231,165,52,218,181,110,5,128,
30,128,23,26,174,18,21,20,82,86,179,185,223,101,219,160,196,97,37,90,115,147,147,169,77,211,189,249,146,93,73,88,
230,130,47,176,92,147,160,77,22,47,219,130,36,87,33,13,76,244,245,44,168,167,145,209,74,195,169,175,97,177,7,202,
164,225,25,197,198,74,233,155,48,248,170,184,106,177,175,66,78,51,139,186,107,83,76,245,56,135,72,88,237,92,45,138,
152,199,68,52,0,247,196,60,119,27,110,117,30,23,238,93,77,12,143,15,77,233,75,206,233,216,125,15,52,223,75,56,
197,211,84,232,53,73,89,93,197,121,205,219,91,187,217,119,174,203,103,25,229,167,168,168,169,151,173,168,154,73,95,242,
164,113,113,250,87,109,10,113,130,180,85,145,243,204,70,46,182,38,126,18,188,220,165,198,219,111,180,199,123,172,205,27,
73,177,178,128,139,27,160,176,177,75,151,68,157,62,84,184,81,36,48,246,41,115,53,6,88,48,157,148,210,51,84,153,
126,168,142,33,99,164,109,84,26,218,100,100,102,253,202,57,27,105,210,119,44,69,134,199,204,177,54,61,72,161,55,89,
26,219,185,5,12,89,82,178,53,50,167,138,166,12,141,213,49,100,30,8,64,16,131,110,196,32,55,64,45,178,164,22,
236,64,45,178,2,2,160,32,22,217,0,178,16,89,0,181,148,2,202,129,100,32,178,1,109,238,128,159,74,2,16,11,
110,128,91,116,3,138,2,44,128,159,54,200,2,0,128,32,28,144,4,3,154,1,186,0,128,32,28,80,4,4,217,0,
230,128,110,128,93,0,228,128,181,182,217,0,228,128,121,2,2,16,18,160,33,80,16,17,207,146,2,80,4,5,121,160,
8,9,64,16,3,178,1,100,0,249,84,1,0,239,84,16,128,149,0,178,160,32,8,7,20,0,142,244,4,89,1,54,
64,44,133,38,200,5,187,148,22,4,119,42,81,110,229,1,54,217,5,133,144,182,99,73,186,133,209,124,68,233,238,75,
133,23,196,52,158,194,165,204,212,31,17,58,79,201,62,132,185,146,131,226,36,48,252,147,232,82,230,200,211,124,69,132,
111,63,128,239,65,88,185,35,100,105,73,240,62,166,100,16,201,206,55,252,210,177,115,92,102,248,208,159,37,245,50,205,
129,247,253,237,255,0,52,172,116,215,25,177,97,165,201,125,76,204,202,105,47,110,165,247,252,210,176,117,23,25,202,134,
18,123,52,95,83,51,54,142,119,27,10,121,143,146,51,236,88,58,177,92,43,172,228,199,47,173,39,101,78,94,203,238,
54,89,133,213,184,11,82,207,234,221,236,90,158,34,11,235,46,180,115,233,228,216,153,45,84,165,236,203,184,200,48,106,
243,194,138,162,223,221,59,216,176,120,186,124,165,214,142,68,119,63,140,127,228,203,217,151,113,183,6,3,94,225,189,28,
253,215,141,222,197,166,120,218,107,235,46,179,177,195,238,103,27,37,174,148,189,151,220,110,199,128,87,216,94,150,97,229,
97,90,37,141,167,202,71,109,75,115,24,221,87,165,46,166,109,193,150,107,164,36,10,103,143,43,86,153,227,233,174,19,
178,195,238,67,23,54,255,0,134,253,104,232,67,146,49,89,222,68,20,83,74,224,210,226,24,194,235,1,196,237,201,106,
242,140,14,108,183,27,90,10,242,213,126,51,1,202,117,150,45,234,201,191,114,44,202,28,102,82,220,78,42,205,40,158,
91,48,97,117,20,53,189,67,219,164,181,183,177,93,190,11,17,26,177,210,71,206,183,79,147,214,192,215,240,83,91,21,
205,10,17,87,138,213,81,96,17,141,17,73,62,167,91,240,137,226,227,228,104,54,92,154,218,20,35,60,75,218,151,239,
173,157,54,92,177,57,165,92,62,75,13,80,148,238,249,219,218,223,244,197,106,226,215,198,122,252,221,152,32,195,49,10,
60,43,14,234,195,162,124,110,155,81,241,88,198,219,75,13,189,39,204,186,92,179,5,42,208,149,106,188,55,183,75,225,
238,62,155,187,173,212,81,203,113,52,50,220,13,175,7,7,43,236,81,141,180,96,237,215,47,81,226,115,22,50,252,103,
27,146,160,56,245,13,187,33,97,228,219,241,242,158,43,189,192,225,86,30,146,143,15,15,73,242,125,213,103,210,206,49,
243,174,159,152,181,69,113,71,189,237,103,54,73,36,168,153,210,202,242,247,184,220,184,243,92,168,197,65,89,108,58,26,
181,170,98,38,234,84,119,147,225,32,50,202,220,138,22,59,120,62,9,91,94,92,248,160,121,107,121,233,43,129,138,198,
83,165,169,179,214,228,91,157,197,227,239,58,112,109,46,102,122,24,178,142,32,235,126,231,125,187,218,186,201,102,116,215,
9,237,168,238,27,27,47,168,250,140,223,113,213,160,139,194,239,154,176,242,173,62,51,149,242,11,22,190,163,234,7,40,
214,53,191,188,56,159,34,121,78,155,225,35,220,54,46,43,232,51,203,226,152,29,101,53,67,135,130,76,69,248,136,201,
93,182,31,25,9,175,164,186,207,159,103,27,157,197,97,170,53,224,165,111,233,125,199,39,170,112,190,214,242,174,110,146,
60,203,161,37,180,166,151,95,98,173,205,122,14,228,152,246,222,215,77,34,186,111,132,129,17,39,107,38,145,21,38,246,
23,48,188,142,5,77,52,109,241,121,219,97,120,232,231,144,248,145,72,239,35,73,88,202,172,86,214,109,165,128,173,83,
232,193,191,83,54,163,193,107,158,237,168,234,15,248,78,246,45,47,23,77,125,101,214,142,194,150,65,140,155,213,70,126,
204,187,141,248,50,205,123,192,253,199,81,234,207,177,113,231,152,83,95,89,117,157,206,31,114,24,217,171,248,25,123,47,
184,181,70,90,196,99,140,145,69,62,223,242,202,144,199,210,111,233,46,179,60,78,228,113,212,227,127,3,47,101,145,79,
73,95,77,131,79,77,75,75,85,214,213,29,51,188,68,108,35,6,225,163,202,119,62,64,21,157,90,115,168,167,57,43,
71,102,190,30,63,87,1,48,216,12,110,31,5,82,134,30,148,244,170,234,155,209,122,160,181,168,173,95,89,235,151,50,
75,140,209,147,8,174,3,248,37,71,170,119,177,111,142,42,155,250,203,172,233,234,100,120,200,255,0,149,47,101,247,24,
217,132,87,72,118,163,168,245,78,246,44,158,42,154,250,203,173,26,169,228,88,202,155,40,203,217,151,113,177,30,3,94,
231,1,224,85,27,255,0,202,119,177,107,150,54,154,250,203,173,28,202,91,154,198,201,165,224,101,236,190,227,209,80,228,
156,66,72,131,157,11,154,59,194,234,235,102,244,147,178,103,185,203,183,188,199,84,138,147,131,70,247,220,61,127,38,173,
30,88,166,118,255,0,55,88,206,4,98,151,37,215,198,223,222,139,173,216,179,142,109,77,240,156,122,251,223,99,105,175,
163,115,159,81,149,43,218,219,248,36,190,102,146,185,48,204,169,183,244,142,147,21,184,172,108,85,252,19,234,56,149,120,
29,108,18,22,154,105,189,89,246,46,125,44,101,57,45,171,172,242,120,221,206,226,232,202,206,156,189,151,220,105,63,15,
168,99,117,58,9,90,59,75,8,91,213,104,189,140,234,170,101,149,224,175,40,53,234,125,198,3,3,239,107,31,66,217,
166,142,28,176,210,226,55,41,240,138,185,154,28,218,105,136,60,196,110,63,177,104,169,138,132,118,181,214,118,152,92,139,
21,89,41,70,156,189,151,220,90,108,34,170,48,75,169,230,22,223,120,221,236,82,56,152,75,133,117,155,43,100,88,138,
107,92,37,236,190,227,73,212,238,107,172,230,150,158,241,101,189,77,51,169,150,22,81,118,146,183,78,162,142,101,182,184,
244,172,147,52,206,157,184,74,134,139,124,97,233,86,230,42,11,140,157,34,251,184,122,82,229,209,92,100,134,131,248,67,
210,165,204,148,23,25,154,58,89,37,4,197,27,228,3,98,88,210,235,122,22,18,168,163,181,216,228,210,193,212,171,174,
156,92,186,19,126,227,60,120,101,83,141,133,52,254,169,222,197,174,88,136,46,21,214,142,109,60,163,17,55,170,156,189,
153,119,25,134,17,87,183,238,105,253,83,189,139,15,26,135,26,235,71,37,100,120,159,71,47,102,93,198,70,97,21,87,
222,154,127,84,239,98,193,226,161,198,186,209,200,167,145,98,30,218,114,246,101,220,100,56,101,67,65,253,203,55,170,119,
177,99,227,17,127,89,117,163,115,201,235,197,127,117,47,102,93,197,77,12,224,127,7,156,255,0,132,239,98,190,26,60,
107,173,26,222,93,89,127,151,47,102,93,197,60,14,107,216,65,49,255,0,13,222,197,151,133,143,26,235,70,183,128,171,
123,40,75,217,151,113,137,244,211,95,247,153,125,91,189,139,53,82,60,107,172,226,212,194,85,95,82,94,203,238,48,154,
121,71,242,50,15,208,62,197,158,154,227,56,207,11,81,125,87,212,251,138,186,25,63,171,147,230,149,84,215,25,174,84,
38,190,171,234,101,58,167,252,135,252,210,178,210,70,167,70,92,79,169,149,115,31,242,93,232,42,169,35,92,169,203,137,
245,21,210,238,195,232,43,43,163,94,132,184,134,147,216,125,9,115,29,7,196,70,147,125,239,232,84,154,47,136,88,246,
33,44,248,133,187,144,154,44,91,181,5,152,178,11,16,70,200,75,11,42,65,100,2,197,0,178,1,107,240,64,44,168,
28,212,4,121,194,16,149,64,64,66,16,158,74,1,101,65,22,221,0,178,0,128,88,32,10,0,168,30,100,3,185,0,
242,32,28,249,32,28,80,4,3,202,128,32,28,71,98,1,216,128,141,144,19,193,0,243,32,0,108,128,148,4,131,178,
0,119,64,66,2,84,4,42,2,2,57,168,5,247,84,18,160,33,80,16,11,32,38,200,8,178,128,42,9,64,69,182,
178,0,70,200,0,64,74,20,158,37,0,176,64,69,148,2,200,5,185,160,28,149,4,160,27,160,23,239,64,47,229,80,
17,115,218,128,155,148,176,187,23,61,165,11,118,46,235,252,111,165,44,138,164,248,201,212,224,62,49,244,169,100,101,225,
39,198,78,183,252,163,233,77,21,196,95,11,62,83,35,172,144,126,27,189,42,104,174,33,225,170,114,153,61,108,191,214,
56,121,211,69,113,23,198,42,175,172,250,201,235,230,229,43,254,114,154,17,226,51,241,170,220,183,214,72,169,168,31,203,
201,243,138,158,14,60,70,75,25,93,125,119,214,203,120,93,85,255,0,132,204,63,76,167,130,135,37,27,22,63,19,233,
37,214,201,240,218,187,223,194,166,31,166,84,240,80,228,162,172,195,21,233,101,214,203,140,75,16,110,194,186,164,14,233,
10,199,197,233,61,177,93,70,229,155,227,150,165,94,94,211,46,220,99,22,103,12,78,172,121,38,119,181,98,240,180,95,
212,93,70,232,103,217,148,118,98,103,237,62,243,35,113,252,113,160,233,198,107,219,228,157,195,246,172,60,75,14,246,211,
93,72,228,71,116,217,188,126,142,46,162,255,0,124,187,203,51,31,199,26,237,67,25,196,47,219,225,15,246,168,240,88,
119,254,92,122,145,157,61,211,230,241,119,88,186,158,220,187,204,195,50,227,192,91,223,172,67,215,187,218,176,241,12,63,
163,93,72,228,173,214,231,27,60,114,167,183,46,240,51,38,63,249,106,191,215,187,218,158,33,134,244,107,168,171,117,153,
207,219,42,123,111,188,205,30,103,199,89,253,51,93,235,138,194,89,126,29,255,0,150,186,142,85,45,216,102,241,255,0,
87,83,218,102,118,102,236,196,199,93,184,213,104,218,215,18,149,135,147,176,252,132,110,249,99,155,189,184,169,245,144,115,
86,57,107,140,94,170,255,0,158,167,147,176,254,141,27,30,237,51,143,181,79,172,227,86,98,85,213,19,58,73,170,230,
149,206,55,37,238,185,92,234,84,41,193,90,49,72,242,184,252,215,25,136,155,157,90,178,147,124,110,231,87,46,98,7,
6,166,172,199,228,1,243,70,223,7,165,14,224,100,119,19,230,104,250,66,226,99,232,248,196,161,134,91,30,183,208,187,
217,232,247,39,153,188,154,150,35,58,158,185,197,120,58,119,229,203,107,232,140,85,223,74,92,39,158,154,105,39,153,242,
202,226,249,30,75,156,227,196,147,196,174,202,48,81,73,71,97,226,43,87,157,106,146,169,81,222,77,221,190,54,246,178,
155,242,84,212,155,224,50,70,94,15,47,64,88,180,141,244,229,36,206,133,45,100,208,60,57,134,48,121,19,27,79,214,
23,26,165,40,203,83,247,179,188,193,227,234,208,150,148,90,191,244,197,251,209,232,169,179,158,53,4,65,173,173,22,28,
140,109,246,46,178,166,85,66,110,238,61,172,247,24,61,240,51,106,17,209,85,181,127,76,123,141,159,187,188,114,251,85,
51,213,181,106,242,54,31,147,218,115,190,114,179,143,72,189,148,93,185,231,26,60,103,136,255,0,134,22,47,39,195,241,
118,155,97,190,62,108,246,205,123,40,216,143,59,226,101,182,116,177,121,76,97,107,150,81,75,129,62,179,157,79,124,92,
193,171,74,81,246,81,35,58,98,58,174,100,132,254,130,121,38,151,19,50,142,248,56,251,235,148,122,140,236,205,174,113,
188,145,82,187,203,8,90,222,88,150,198,250,206,76,55,113,41,127,121,8,63,246,163,60,121,162,156,186,238,164,164,63,
224,181,107,150,95,46,9,62,179,147,79,117,244,91,188,169,67,217,70,113,152,232,30,1,117,21,37,255,0,185,111,177,
107,120,26,139,100,159,89,204,134,234,176,115,94,117,24,123,40,217,135,50,97,237,112,253,197,73,127,238,91,236,88,203,
7,87,148,250,206,77,61,210,229,239,83,163,15,101,29,122,92,217,66,26,45,67,135,147,216,250,88,221,245,133,199,158,
22,178,250,204,231,211,206,178,186,170,242,166,145,220,160,233,21,148,46,29,94,23,129,186,223,214,225,176,191,235,106,215,
226,245,145,182,88,204,178,174,173,41,71,162,114,94,230,119,89,211,5,75,91,226,225,25,88,91,255,0,232,116,199,253,
41,163,91,137,117,46,227,15,3,150,75,95,135,171,255,0,237,159,121,177,23,77,248,148,39,197,193,242,145,252,236,2,
144,255,0,161,103,31,10,190,170,246,87,113,166,120,28,178,95,231,85,255,0,247,84,252,198,199,195,222,45,161,205,118,
5,147,156,199,52,181,205,57,126,148,2,14,196,108,213,179,194,85,228,199,217,93,198,151,149,101,155,85,106,223,254,233,
247,152,7,77,213,186,3,89,151,114,99,0,22,22,203,244,187,15,154,177,148,170,191,171,31,101,27,99,151,101,219,124,
61,111,255,0,116,251,205,121,122,100,172,147,119,96,185,79,126,204,10,148,127,161,97,106,175,129,117,46,227,106,195,101,
177,255,0,58,175,255,0,186,125,230,132,221,45,212,29,198,13,150,135,230,224,244,227,253,40,168,212,124,11,169,17,212,
192,65,106,171,83,255,0,219,62,243,155,81,210,156,210,29,240,204,16,126,110,27,11,127,210,178,88,90,143,255,0,8,
195,202,184,58,91,39,55,255,0,228,159,121,206,155,164,167,188,91,222,252,44,126,109,28,99,246,44,188,159,55,195,216,
98,247,79,134,131,212,165,237,203,188,227,212,231,162,73,45,167,167,185,236,96,31,82,206,57,85,246,179,93,93,221,70,
158,168,71,173,179,159,38,120,156,222,209,66,7,145,110,89,76,120,217,193,158,248,117,150,200,163,3,179,189,80,225,28,
62,133,154,202,33,206,113,170,111,141,138,91,35,19,93,217,226,183,86,194,33,250,43,106,201,233,243,156,57,111,143,140,
191,213,234,7,61,215,105,181,225,243,178,232,178,122,124,230,18,223,27,22,214,189,30,163,94,76,241,94,79,243,111,82,
22,197,148,83,231,235,56,115,223,15,25,192,163,236,160,115,214,41,107,9,98,183,43,70,19,200,212,120,187,75,243,147,
152,165,170,75,217,53,229,207,56,195,157,180,241,143,208,11,108,50,138,11,131,180,224,214,223,27,53,147,250,107,169,24,
142,116,197,79,198,150,19,229,137,167,235,11,63,36,209,224,79,173,156,127,156,28,201,253,41,71,217,139,247,163,3,179,
110,32,92,72,117,56,61,190,15,31,177,102,178,202,92,253,108,226,203,119,24,214,239,120,251,16,238,49,187,54,226,133,
182,18,192,63,238,241,251,22,75,44,163,196,250,223,121,166,166,238,51,22,172,165,31,98,31,148,214,57,155,21,226,38,
135,255,0,15,31,217,91,124,159,71,137,245,190,243,128,247,97,153,45,106,113,246,33,249,74,187,52,227,60,171,0,29,
208,199,246,85,89,117,14,79,107,239,53,203,118,121,175,5,107,127,182,31,148,179,115,118,62,193,102,226,146,176,127,101,
173,111,212,20,121,102,25,237,130,237,239,51,134,238,115,168,43,71,19,37,208,162,189,209,7,55,230,46,88,197,79,164,
123,21,89,94,23,209,162,61,221,231,156,24,185,246,119,20,57,191,49,17,111,126,42,188,206,3,246,42,178,188,47,163,
70,185,110,239,60,106,222,55,62,181,220,97,57,171,48,223,108,106,183,214,149,159,147,176,222,141,117,28,103,187,76,239,
237,149,61,166,71,221,78,96,63,211,117,222,180,171,228,236,55,163,93,70,63,44,243,191,182,84,246,153,141,217,151,48,
59,250,115,16,245,238,89,44,6,25,127,151,30,163,76,247,93,157,63,245,181,61,182,80,230,44,116,241,198,107,207,248,
238,246,172,188,71,15,232,215,82,52,203,117,89,195,219,140,169,237,203,188,196,236,111,24,120,223,22,173,35,190,103,123,
86,75,9,65,108,130,234,71,30,123,162,205,39,169,226,170,123,114,239,49,156,87,19,60,113,26,163,254,43,189,171,53,
134,164,190,162,234,52,60,239,48,123,113,19,246,159,121,140,215,214,155,222,178,114,127,188,43,47,3,79,146,186,141,15,
51,198,61,181,165,214,199,134,85,219,122,153,126,121,87,193,67,137,24,60,126,37,255,0,153,46,182,65,169,168,39,121,
229,62,87,21,85,56,241,24,60,110,33,255,0,152,250,217,95,8,156,141,230,121,253,37,116,35,196,98,241,117,158,217,
190,178,12,210,158,50,59,210,154,49,226,48,120,138,175,235,62,177,214,72,78,239,119,165,93,21,196,71,94,167,41,145,
173,246,248,196,249,211,69,19,195,79,148,198,167,115,113,244,165,145,60,44,248,198,167,118,149,108,79,9,46,50,46,238,
212,177,52,229,198,9,61,168,77,38,46,85,23,96,157,144,92,110,16,132,20,2,200,5,187,21,4,119,32,7,177,64,
44,121,42,98,45,189,208,19,176,224,133,33,8,20,1,80,16,5,0,228,169,69,148,33,22,61,170,130,80,17,196,160,
33,1,59,32,29,200,1,60,144,3,116,2,219,32,5,0,243,160,8,7,36,3,159,4,3,100,4,132,4,141,208,15,
165,64,21,3,100,0,168,8,84,11,32,22,217,0,64,77,144,17,101,10,5,187,16,132,217,82,216,130,54,64,44,160,
38,198,246,84,11,40,44,77,172,128,91,117,74,0,80,132,219,145,224,133,22,238,64,69,144,18,27,186,1,110,228,40,
182,232,65,100,4,105,64,72,8,91,17,101,9,97,109,249,170,91,11,20,33,32,121,80,182,26,80,150,0,40,5,149,
184,34,220,236,128,16,128,139,119,32,22,237,80,164,219,116,4,33,69,137,230,128,91,126,228,3,135,149,11,114,124,168,
84,216,5,75,25,105,19,126,74,88,201,72,93,44,85,50,110,120,93,75,25,105,141,69,44,28,217,66,111,197,101,99,
91,145,146,106,167,205,75,5,53,131,99,132,27,1,204,147,114,227,223,192,121,130,194,20,212,100,229,194,205,216,140,100,
171,81,167,66,214,140,47,110,118,221,219,124,239,82,232,72,215,178,217,115,135,98,64,67,36,139,180,219,130,140,217,23,
99,32,113,88,216,223,25,151,18,17,205,99,99,98,168,72,144,246,169,162,102,170,23,108,164,115,88,184,155,99,90,197,
250,227,218,166,129,179,198,9,19,30,210,166,129,146,196,62,50,226,115,218,86,58,6,232,226,31,25,149,181,46,3,138,
199,193,155,163,139,104,184,171,112,219,82,199,193,155,150,53,241,153,89,90,71,61,214,14,145,201,134,61,174,19,97,152,
131,199,225,89,96,232,35,147,28,206,75,132,200,49,71,15,194,88,60,58,55,199,55,146,225,45,239,172,159,44,169,226,
200,216,179,137,174,18,237,197,164,190,238,62,149,30,25,27,99,157,79,140,184,197,157,111,140,176,241,100,109,89,212,184,
199,190,175,249,71,210,175,139,32,243,169,113,149,118,45,33,252,53,124,89,26,222,115,62,51,27,177,55,223,227,149,151,
139,163,84,179,105,62,19,19,177,23,159,194,43,37,65,26,37,154,73,240,152,159,94,109,96,229,154,162,113,231,153,55,
170,230,7,213,184,254,17,91,21,36,112,231,141,151,25,137,213,46,237,43,53,76,227,203,22,248,202,26,147,127,140,86,
74,8,212,241,79,140,161,168,185,226,170,129,170,88,150,80,206,123,86,90,6,183,136,100,117,199,181,93,19,15,14,200,
51,30,212,209,35,172,202,153,73,230,174,137,131,172,202,153,15,106,186,38,14,179,43,214,21,116,77,126,21,142,176,158,
106,232,143,8,200,214,82,198,62,16,141,74,216,197,204,141,73,99,29,34,47,229,86,196,210,23,41,98,105,4,177,142,
144,86,195,72,131,116,38,145,10,152,182,44,132,185,58,79,52,2,200,5,187,16,132,217,0,210,128,91,116,4,217,9,
98,44,130,196,216,91,189,5,133,183,65,97,109,208,88,89,1,22,243,32,176,210,130,196,218,200,44,69,183,84,11,33,
44,44,151,45,136,182,233,114,15,74,92,88,113,64,78,148,2,200,8,177,64,45,216,132,34,214,42,139,11,32,176,183,
122,11,19,101,5,136,228,168,177,54,80,17,109,149,22,33,66,5,74,57,161,8,178,2,119,64,46,128,142,72,8,64,
16,19,233,64,66,1,205,1,40,9,27,132,4,160,28,182,64,70,215,64,57,160,8,2,0,128,155,110,161,108,2,20,
148,2,201,113,97,100,184,176,226,151,2,219,32,177,32,30,196,185,108,44,151,37,137,178,92,182,34,214,80,88,90,221,
136,44,77,144,88,88,161,108,78,146,130,194,200,44,52,148,45,137,210,80,88,157,37,46,44,52,160,177,22,66,216,157,
5,5,134,132,22,35,74,11,13,37,9,96,26,130,196,233,65,97,160,223,130,11,17,160,221,5,134,130,18,226,192,179,
185,9,98,11,59,144,182,35,73,236,66,88,89,5,133,141,144,88,105,217,0,32,219,116,22,32,52,223,130,20,157,55,
217,1,4,88,160,22,64,3,77,144,168,105,231,117,11,113,99,197,5,200,33,82,92,161,110,246,66,18,26,132,36,55,
100,50,69,128,238,80,168,148,50,185,5,66,233,11,238,150,42,145,55,221,75,25,41,19,169,44,100,166,72,114,150,51,
83,44,31,96,165,140,213,66,117,247,169,98,248,66,68,133,52,76,149,82,194,66,166,137,154,170,72,152,219,138,154,38,
74,187,2,82,154,37,240,236,176,155,180,168,226,102,171,178,253,118,202,104,153,248,114,58,243,218,166,128,241,150,79,132,
59,181,93,1,227,44,117,199,181,52,71,135,101,76,166,220,83,68,197,214,101,76,167,129,87,68,193,215,101,76,132,243,
87,68,193,214,100,117,133,93,19,23,84,141,106,216,197,212,42,92,173,140,28,202,151,27,171,99,91,153,26,138,182,38,
152,212,150,38,144,36,158,105,98,105,17,115,101,108,98,228,70,246,230,130,228,219,100,37,200,177,66,92,89,9,113,230,
221,82,11,121,144,13,37,1,33,137,113,98,67,124,137,113,162,52,27,165,198,136,210,151,37,153,58,118,75,139,13,9,
113,162,78,158,228,184,176,211,126,73,113,98,116,32,176,208,151,37,134,158,197,69,137,211,220,130,195,72,183,5,5,136,
44,236,10,139,13,29,200,44,52,130,130,195,74,18,195,66,11,13,40,44,78,132,45,136,44,236,66,88,104,65,98,52,
114,65,97,164,246,32,176,208,130,197,116,158,228,37,128,105,236,64,78,147,216,130,196,88,223,130,11,11,110,130,194,197,
9,98,45,114,130,195,78,202,220,88,139,32,177,54,238,75,139,17,100,32,182,200,8,64,16,11,32,177,30,101,72,69,
144,4,22,28,208,132,91,110,40,1,226,128,128,128,157,138,2,57,160,28,208,2,128,183,122,1,123,40,5,246,84,4,
4,32,37,64,72,66,160,2,20,155,30,197,0,178,22,197,172,133,176,177,65,98,116,237,197,5,134,157,144,182,26,74,
11,18,26,80,88,157,54,65,98,67,123,208,88,105,22,75,150,195,72,236,80,88,144,212,184,177,33,189,200,91,19,160,
37,204,180,70,130,165,203,160,198,130,151,42,131,39,171,238,75,151,193,147,213,169,114,248,54,4,71,177,46,95,6,201,
234,202,92,190,9,147,213,166,144,240,76,117,102,246,182,201,113,224,152,234,138,105,15,4,199,86,151,30,13,145,213,239,
192,165,200,233,177,213,165,201,224,216,208,123,18,228,208,1,151,226,21,185,52,6,142,228,184,208,35,65,236,75,147,68,
104,9,114,104,145,161,46,52,70,141,213,185,52,70,132,184,209,26,15,98,92,104,142,175,126,10,92,186,36,117,101,46,
52,65,97,236,75,141,18,52,241,37,91,146,196,117,125,201,113,162,70,130,54,178,92,88,145,25,75,139,14,173,46,52,
72,44,59,108,151,22,35,171,41,113,162,4,103,177,46,52,73,234,207,98,13,18,52,145,201,46,44,70,147,126,8,6,
148,4,17,100,4,89,64,44,74,165,38,198,202,25,92,89,75,23,72,155,33,110,66,23,72,92,165,134,144,212,82,195,
76,106,239,75,23,76,157,74,88,203,76,107,75,15,8,53,148,176,211,26,146,197,211,39,95,122,88,105,141,73,97,166,
46,82,196,114,32,223,181,91,24,220,110,130,236,119,32,184,185,37,9,118,69,138,18,195,73,75,139,50,116,242,84,150,
26,13,210,226,204,6,21,46,52,89,58,85,185,116,73,12,82,227,68,158,175,177,46,93,1,213,165,198,129,61,81,82,
229,240,68,245,93,201,164,95,6,88,70,154,69,240,100,245,91,112,83,72,190,9,146,35,61,138,233,15,4,201,234,212,
210,30,8,131,23,114,186,68,116,216,17,238,154,67,193,49,213,219,146,92,120,54,52,118,4,185,60,27,35,65,86,228,
240,100,232,178,92,154,12,104,186,92,104,49,162,220,18,228,208,26,18,227,64,104,238,75,141,2,67,82,228,209,35,74,
13,17,166,220,21,185,52,64,106,92,104,146,25,178,92,104,17,160,118,37,198,136,209,116,184,209,39,171,0,37,198,137,
26,18,228,209,29,89,75,141,18,165,155,108,169,52,70,158,105,113,162,52,37,197,136,209,220,151,38,136,12,221,46,52,
70,158,235,37,198,137,6,61,210,228,209,32,198,151,26,36,104,238,75,145,196,104,237,84,88,104,236,75,146,197,75,16,
88,130,221,144,88,130,55,224,130,195,78,200,75,11,114,65,98,45,220,130,196,17,186,18,194,199,130,183,22,32,217,9,
98,8,84,132,112,66,16,128,32,23,236,64,60,232,8,64,74,0,128,159,169,0,230,128,32,23,221,0,80,18,46,133,
68,217,67,35,118,131,11,175,197,39,48,97,244,146,206,241,199,64,217,190,83,192,121,214,154,248,138,84,22,149,89,88,
237,50,188,155,27,154,213,240,56,26,78,111,134,219,23,75,216,189,103,165,135,163,140,197,44,65,197,212,49,159,146,233,
73,35,208,210,23,85,60,255,0,13,23,101,119,234,253,79,127,67,122,44,242,164,20,164,233,199,153,201,183,217,22,187,
75,252,26,230,15,235,232,61,99,190,202,195,229,14,27,137,245,46,243,127,204,246,119,233,41,251,82,252,132,142,141,115,
17,254,95,15,245,142,251,42,252,160,195,113,62,165,222,79,153,236,239,151,79,218,151,228,47,240,101,152,134,230,124,63,
214,59,236,167,202,12,55,20,187,59,202,183,159,206,189,37,62,185,126,66,15,70,121,138,251,77,135,250,215,125,148,249,
65,134,226,151,82,239,35,222,127,59,244,148,253,169,126,65,240,101,152,199,242,184,127,173,119,217,79,148,24,110,39,212,
187,201,243,65,157,242,233,251,82,252,131,224,211,49,142,50,208,122,215,125,148,123,160,195,113,62,165,222,62,103,243,190,
93,63,106,95,144,124,26,230,31,235,104,61,107,190,202,159,40,48,220,82,234,93,230,95,51,249,223,164,167,237,75,242,
21,248,57,204,31,214,208,122,215,125,148,249,65,134,226,125,75,188,124,207,231,124,186,126,212,191,41,63,7,57,132,15,
223,104,61,107,190,202,124,160,195,113,75,169,119,143,153,252,237,125,122,126,212,191,33,31,7,89,130,251,203,65,235,93,
246,85,242,254,27,137,245,46,242,45,232,115,190,93,63,106,95,148,183,193,222,61,127,223,168,61,99,190,202,159,40,48,
220,79,169,119,153,252,208,103,94,146,159,181,47,200,100,29,27,102,11,95,174,195,253,107,190,202,159,40,48,252,82,236,
239,50,91,208,103,60,53,41,245,203,242,23,248,56,199,199,242,212,30,177,223,101,79,47,225,248,159,103,121,177,111,69,
156,47,243,41,245,203,242,146,58,57,199,120,117,244,35,244,221,246,86,62,95,161,196,251,59,205,139,122,60,219,134,165,
62,185,126,82,205,232,219,29,252,98,131,231,187,236,169,229,234,28,151,217,222,102,183,164,205,22,218,180,250,229,249,76,
131,163,44,121,205,212,39,161,177,254,219,189,138,121,122,143,37,246,119,153,124,211,230,94,150,159,222,252,166,212,125,19,
230,73,5,219,54,30,124,178,217,79,47,81,228,190,194,61,235,177,177,219,90,31,127,242,153,135,67,249,160,183,105,112,
239,94,20,242,245,46,75,236,49,249,179,197,240,215,135,84,255,0,40,248,33,204,161,161,198,124,60,2,109,251,232,79,
47,82,228,190,195,37,189,142,45,255,0,159,14,169,254,82,195,162,12,202,127,156,97,190,188,41,229,234,92,151,216,95,
155,44,82,255,0,62,29,83,252,165,36,232,155,48,197,241,170,48,255,0,52,183,83,203,212,185,47,176,206,59,216,98,
229,178,188,58,167,249,76,39,162,252,116,113,168,161,249,229,101,229,218,92,151,216,103,243,87,141,123,43,67,239,119,20,
119,70,56,227,13,157,83,67,219,241,157,236,79,47,82,228,190,192,183,168,199,189,149,161,247,187,138,142,141,49,147,252,
238,135,210,239,98,190,94,165,201,125,132,123,210,230,30,154,31,123,184,131,209,174,51,248,213,15,165,222,197,124,191,71,
146,251,8,247,164,204,56,43,67,239,119,20,119,70,216,223,42,154,31,156,239,178,170,207,232,114,95,103,121,174,91,209,
230,124,21,169,253,239,202,98,61,27,230,46,82,225,231,252,87,125,149,154,207,176,252,79,179,188,227,75,122,76,227,130,
165,62,185,126,65,240,109,152,191,172,195,253,107,190,202,190,94,195,241,62,206,243,15,154,60,231,210,83,235,151,228,7,
163,124,195,109,164,195,253,107,190,202,121,123,15,196,251,59,195,222,143,57,244,148,250,229,249,10,158,141,243,23,245,152,
127,173,119,217,79,47,225,184,159,103,121,143,205,22,117,233,41,245,203,242,15,131,140,195,127,223,40,61,107,190,202,121,
127,13,196,251,59,203,243,69,156,250,74,125,114,252,164,124,28,102,18,118,146,131,214,187,236,167,151,240,220,79,179,188,
143,122,44,235,210,83,235,151,228,36,116,109,152,191,172,195,253,107,190,202,121,123,15,196,251,59,199,205,22,117,233,41,
245,203,242,7,116,111,152,129,253,243,15,245,174,251,41,229,252,55,19,234,93,227,230,139,58,244,148,250,229,249,10,252,
28,102,47,235,40,61,107,190,202,121,127,13,197,46,165,222,62,104,179,174,93,63,106,95,144,145,209,198,98,230,250,15,
90,239,178,158,95,195,113,62,165,222,62,104,243,174,93,63,106,95,144,176,232,223,48,145,251,229,7,173,119,217,79,47,
225,248,159,103,121,126,104,243,159,73,79,174,95,144,171,186,53,204,63,214,97,254,181,223,101,60,191,134,226,151,103,121,
30,244,89,215,5,74,125,114,252,132,14,141,179,17,254,87,15,245,174,251,42,249,127,13,197,46,206,241,243,67,157,112,
212,167,215,47,200,91,224,203,49,255,0,91,135,250,215,125,148,242,254,27,138,93,157,227,230,135,57,244,148,250,229,249,
8,248,52,204,64,254,251,135,250,215,125,149,60,191,134,226,151,103,120,249,161,206,125,37,62,185,126,66,167,163,76,196,
6,210,225,254,181,223,101,95,47,225,184,159,103,121,62,104,115,175,73,79,218,151,228,40,122,58,199,218,119,146,135,214,
187,236,167,151,240,220,79,169,119,143,154,28,235,151,79,218,151,229,37,189,27,230,23,110,217,40,45,253,235,190,202,121,
127,13,196,250,151,120,249,161,206,185,116,253,169,126,66,195,163,140,126,214,50,208,122,215,125,149,60,191,135,226,125,75,
188,203,230,135,57,244,148,253,169,126,65,240,109,152,78,194,90,15,90,239,178,158,95,195,113,62,206,241,243,67,156,250,
74,125,114,252,164,142,140,243,17,31,190,225,254,181,223,101,60,191,134,226,151,103,121,143,205,14,115,233,41,245,203,242,
3,209,150,99,254,183,15,31,226,187,236,167,151,240,252,82,234,93,227,230,135,57,244,148,250,229,249,10,158,140,243,16,
31,190,225,254,181,223,101,95,47,225,248,165,212,187,201,243,67,157,122,74,126,212,191,33,79,131,60,198,127,150,195,253,
99,190,202,121,127,13,196,251,59,199,205,6,117,203,167,237,75,242,19,240,97,153,15,242,184,127,173,119,217,79,148,24,
110,39,212,187,201,243,67,157,114,233,251,82,252,132,30,140,179,19,119,51,97,254,181,223,101,62,80,97,184,165,212,187,
203,243,65,157,122,74,126,212,191,33,79,131,108,193,253,117,7,172,119,217,79,148,24,110,39,212,187,199,205,6,119,203,
167,237,75,242,22,29,26,230,31,235,240,255,0,88,239,178,159,40,48,220,79,169,119,149,111,65,157,114,233,251,82,252,
131,224,215,48,237,247,218,2,63,188,119,217,79,47,225,184,159,103,120,249,160,206,249,116,253,169,126,82,147,116,113,152,
34,140,187,172,161,119,112,148,139,250,90,172,115,236,51,118,179,234,253,76,43,111,75,157,211,139,146,149,55,254,230,189,
241,72,243,152,142,15,137,225,79,13,175,163,146,16,237,154,255,0,140,199,121,28,54,93,157,12,85,26,235,248,114,191,
191,168,240,217,182,65,152,229,50,75,27,73,197,61,143,108,95,68,150,163,75,72,183,53,200,58,98,164,89,5,200,231,
177,66,92,93,11,114,46,130,228,130,80,92,144,133,185,96,60,170,50,220,201,28,47,124,173,142,54,57,239,113,179,90,
209,114,79,112,10,74,73,43,183,100,108,165,78,117,102,169,211,139,114,123,18,87,111,161,35,211,81,100,12,199,91,30,
191,7,134,152,17,123,84,73,103,122,5,200,243,174,170,174,117,134,166,236,155,125,8,250,6,95,189,142,123,139,134,156,
161,26,107,249,229,103,212,147,107,214,108,30,141,243,11,77,140,212,30,177,223,101,106,242,246,27,137,245,46,243,176,123,
209,231,124,186,125,114,252,164,30,141,241,251,126,253,65,235,29,246,84,242,254,27,137,245,46,241,243,71,157,175,175,79,
218,151,229,13,232,219,48,184,93,179,80,122,215,125,149,94,125,134,226,125,75,188,45,233,51,182,175,167,79,218,151,228,
50,55,163,76,193,192,205,64,63,197,119,217,88,188,255,0,13,196,250,151,121,177,111,71,156,240,206,159,181,47,200,73,
232,215,30,111,25,168,61,107,190,202,121,127,13,196,250,151,120,249,163,206,120,39,79,218,151,229,35,224,223,48,90,253,
117,5,191,189,119,217,79,47,97,184,159,82,239,31,52,153,215,46,159,181,47,200,79,193,206,56,56,207,135,250,199,125,
149,60,191,135,226,125,75,188,203,230,139,56,225,169,79,218,151,229,39,224,227,28,181,252,35,15,245,142,251,41,229,236,
63,19,234,93,229,91,209,231,30,146,159,181,47,202,75,122,54,199,29,194,163,15,245,142,251,41,229,236,63,19,234,93,
227,230,143,55,244,148,253,169,126,83,35,122,51,199,73,183,132,225,254,177,223,101,79,47,80,226,125,157,230,75,122,92,
215,134,165,62,185,126,83,43,122,48,199,191,25,195,254,123,190,202,158,94,161,201,125,157,230,107,122,108,207,134,173,63,
189,249,76,205,232,179,31,119,10,156,60,159,239,29,236,83,203,212,121,47,179,188,203,230,167,48,91,107,67,239,126,83,
35,122,40,204,100,219,174,195,207,248,170,121,118,143,37,246,24,252,215,99,150,218,208,251,223,148,200,222,136,115,51,191,
151,195,189,114,121,118,143,37,246,15,155,28,98,219,94,29,83,252,166,102,244,53,154,139,172,217,176,219,218,255,0,194,
7,181,60,185,75,146,251,12,126,109,113,75,91,175,14,169,254,82,237,232,99,52,7,128,233,240,193,127,250,150,251,84,
121,237,46,75,236,51,91,219,226,54,186,241,246,103,249,76,167,161,92,208,29,111,9,194,73,255,0,181,51,218,162,207,
41,242,95,96,249,185,173,181,87,143,179,63,202,80,244,51,154,3,172,106,112,173,187,42,88,127,106,121,118,151,37,246,
21,111,113,136,127,231,199,217,159,229,49,158,136,51,27,69,205,70,29,191,100,192,167,151,169,242,95,97,154,222,203,18,
255,0,207,135,179,62,227,3,250,40,204,13,223,175,161,245,138,172,246,151,37,246,25,124,215,98,222,202,240,234,151,113,
140,244,89,142,129,115,83,69,243,138,60,246,151,37,246,25,45,234,241,190,154,29,82,238,40,122,48,198,135,243,154,47,
156,125,137,229,234,92,151,216,87,189,78,55,211,67,239,119,20,61,25,227,87,222,170,139,210,239,98,203,203,180,185,47,
176,199,230,155,48,123,43,67,239,119,15,131,92,104,31,225,84,62,151,123,20,242,245,30,75,236,39,205,46,97,233,161,
247,187,138,158,141,113,171,237,85,69,233,119,177,95,47,81,228,190,194,61,233,51,30,10,208,251,221,195,224,215,27,63,
206,104,109,249,206,246,39,151,168,242,95,103,121,143,205,38,101,233,161,247,191,40,248,53,198,121,213,81,124,231,123,19,
203,244,121,47,176,45,232,243,31,77,15,189,220,71,193,190,53,248,213,15,206,119,177,60,191,71,146,251,59,200,247,163,
204,189,53,63,189,249,74,30,141,113,219,237,81,65,111,207,119,217,89,249,126,135,37,246,119,154,158,244,121,173,245,85,
167,215,47,202,79,193,174,60,120,84,80,124,247,125,148,242,245,14,75,236,239,35,222,139,54,244,180,254,247,229,35,224,
211,48,91,247,234,15,88,239,178,158,95,195,242,95,103,121,143,205,30,109,233,105,245,203,242,131,209,166,96,104,185,159,
15,245,142,251,42,249,127,15,201,125,157,230,63,52,89,191,165,167,215,47,202,99,248,58,199,135,243,140,63,214,63,236,
169,229,252,63,38,93,157,230,95,52,57,199,165,167,215,47,202,72,232,231,31,229,54,31,235,29,246,85,242,254,31,137,
246,119,152,189,232,179,143,73,79,174,95,148,124,28,230,1,194,106,15,88,239,178,158,95,195,242,101,217,222,79,154,44,
227,210,83,235,151,229,39,224,227,48,158,18,225,254,177,223,101,60,191,135,226,125,157,228,123,209,103,62,146,159,92,191,
33,31,7,25,135,250,218,15,88,239,178,158,95,195,113,62,206,241,243,69,156,250,74,125,114,252,132,30,142,51,16,254,
87,15,245,174,251,42,249,127,13,196,251,59,204,126,104,179,175,73,79,174,95,144,175,193,198,97,63,202,225,254,181,223,
101,60,191,134,226,125,157,228,249,161,206,189,37,62,185,126,81,240,111,152,255,0,173,195,253,107,190,202,121,127,13,197,
46,206,241,243,67,157,122,74,125,114,252,128,244,111,152,128,253,247,15,245,174,251,41,229,252,55,20,187,59,199,205,14,
117,233,41,245,203,242,21,248,59,204,31,214,208,122,215,125,149,124,191,134,226,151,82,239,42,222,135,58,229,211,246,165,
249,75,124,28,102,35,194,92,60,255,0,138,239,178,158,95,195,113,75,179,188,143,122,28,235,210,83,235,151,228,32,116,
111,152,201,253,243,15,245,174,251,41,229,252,55,19,234,93,228,249,161,206,185,116,253,169,126,66,223,6,153,142,223,190,
225,254,181,223,101,60,191,134,226,151,103,120,249,161,206,125,37,62,185,126,66,62,13,179,24,227,46,31,235,93,246,83,
203,248,110,39,212,187,199,205,14,117,233,41,245,203,242,17,240,107,152,255,0,173,195,253,107,190,202,121,127,13,196,251,
59,204,126,104,115,175,73,79,218,151,228,35,224,219,49,112,50,225,254,181,223,101,60,191,134,226,125,157,229,249,160,206,
189,37,62,185,126,66,15,70,249,136,127,43,135,250,199,125,148,249,65,134,226,151,103,121,62,103,243,191,73,79,174,95,
148,167,193,206,97,39,247,218,15,88,239,178,159,40,48,220,79,169,119,143,153,252,239,151,79,218,151,229,32,244,113,152,
0,253,246,131,214,187,236,171,242,131,13,196,250,151,121,30,243,249,223,46,159,181,47,202,75,122,54,204,46,254,90,131,
214,59,236,169,242,131,13,197,46,165,222,85,188,254,119,195,82,159,181,47,202,79,193,190,96,27,117,180,30,181,223,101,
62,80,97,184,159,82,239,31,51,217,215,164,167,237,75,242,149,119,70,217,134,251,75,135,250,199,125,149,126,80,97,184,
159,82,239,35,222,123,59,224,157,63,106,95,144,55,163,60,198,77,186,236,63,214,59,236,167,202,12,55,19,236,239,11,
121,236,239,151,79,174,95,144,147,209,166,97,110,238,154,131,214,59,236,167,202,28,55,19,236,239,47,204,246,117,233,41,
245,203,242,28,172,71,39,99,216,123,92,247,209,137,216,222,46,167,126,191,163,143,208,185,116,51,108,53,103,101,43,62,
125,95,161,231,115,93,239,115,188,185,57,202,146,156,87,12,30,151,103,210,236,60,255,0,254,247,93,145,226,26,107,83,
32,221,83,18,150,66,17,186,16,32,22,84,15,161,0,250,144,11,249,80,18,128,31,165,64,21,1,64,44,47,117,64,
29,234,21,23,0,18,161,146,71,103,45,224,19,102,12,97,180,172,38,56,88,53,77,40,23,210,222,238,243,192,46,14,
97,141,142,18,150,155,214,248,17,234,247,33,185,122,187,161,199,44,52,29,160,181,206,92,75,155,157,236,93,124,7,171,
197,179,29,62,8,207,121,50,204,81,196,200,73,107,231,3,80,213,206,223,40,246,184,249,151,85,131,203,37,138,126,49,
140,109,223,98,230,248,46,99,222,238,143,119,20,50,36,242,125,206,69,70,48,212,231,183,95,13,185,79,142,78,250,246,
35,204,203,139,98,115,200,100,151,18,172,115,143,19,215,56,125,0,217,119,113,193,208,138,178,130,234,71,204,43,238,151,
54,175,55,82,166,42,163,111,249,218,236,77,35,25,174,174,63,207,234,253,123,253,171,47,22,163,200,93,72,209,229,204,
197,237,196,212,246,229,222,84,226,24,128,225,136,85,250,247,251,83,197,168,242,23,82,30,93,204,150,204,77,79,110,93,
229,14,37,136,91,248,194,175,215,191,218,158,45,71,144,186,144,242,238,101,246,154,158,220,187,202,156,71,16,252,161,87,
235,223,237,79,22,163,200,93,72,121,119,50,251,77,79,110,93,227,223,44,71,242,141,103,175,127,181,60,90,143,33,117,
32,179,220,203,237,53,61,185,119,143,124,241,27,127,24,214,122,247,251,83,197,104,242,23,82,47,151,179,47,180,212,246,
229,222,65,196,241,31,202,53,158,189,254,212,241,106,60,133,212,137,229,220,203,237,53,61,185,119,149,56,150,34,127,164,
106,253,123,253,170,248,181,30,66,234,67,203,153,143,218,106,123,114,239,3,18,196,71,12,70,179,215,191,218,158,43,71,
144,186,144,242,238,100,191,212,212,246,229,222,79,190,120,151,229,42,207,94,255,0,106,158,43,71,144,186,145,124,189,153,
125,166,167,183,46,240,113,60,75,242,141,95,175,127,181,60,86,143,33,117,34,121,119,50,251,77,79,110,93,228,123,233,
137,91,108,74,179,215,191,218,158,43,71,144,186,145,124,189,153,112,98,106,123,114,239,30,250,98,127,148,107,61,123,253,
169,226,180,121,11,169,15,47,102,95,105,169,237,203,188,169,197,113,33,253,35,89,235,223,237,87,197,104,242,23,82,39,
151,115,47,180,212,246,229,222,71,190,184,151,17,137,86,122,247,251,84,241,90,60,133,212,139,229,220,203,237,53,61,185,
119,147,239,190,40,63,164,235,61,123,253,170,120,165,30,66,234,70,94,95,204,254,211,83,219,151,120,247,223,20,252,167,
89,235,221,237,79,20,163,200,93,72,190,95,204,254,211,83,219,151,120,247,227,20,183,241,157,103,175,119,181,60,82,143,
33,117,33,242,131,51,251,85,79,110,93,227,223,172,88,127,74,86,122,247,123,83,196,232,242,23,82,50,91,162,205,23,
250,170,158,220,187,201,247,235,21,227,239,149,95,174,119,181,79,19,163,200,93,72,171,116,57,157,239,227,53,61,185,119,
143,126,177,82,55,196,235,61,115,189,168,176,116,121,11,169,21,238,143,51,127,234,106,123,114,239,35,223,140,80,255,0,
73,86,122,247,123,85,241,74,60,133,212,140,62,80,102,95,105,169,237,203,188,175,190,248,157,255,0,140,171,61,123,253,
170,248,173,30,66,234,70,47,62,204,190,211,83,219,151,121,30,251,98,127,148,170,253,123,253,169,226,180,121,11,169,19,
203,185,151,218,106,123,114,239,39,223,124,83,242,149,103,175,127,181,60,86,143,33,117,33,229,236,203,237,53,61,185,119,
145,239,198,43,203,20,173,255,0,196,63,218,158,41,71,144,186,144,242,254,103,246,170,158,220,187,201,247,223,21,252,167,
91,235,223,237,79,20,161,200,93,72,121,127,51,251,77,79,110,93,227,223,124,83,242,157,104,255,0,29,254,212,241,90,
60,133,212,135,151,243,63,180,212,246,229,222,71,190,216,165,255,0,140,235,125,123,253,169,226,180,121,11,169,15,47,102,
95,105,169,237,203,188,143,125,177,78,88,157,103,175,127,181,60,86,143,33,117,34,121,123,50,251,77,79,110,93,228,251,
237,138,126,83,172,245,239,246,167,138,209,228,46,164,60,189,153,125,166,167,183,46,242,125,247,197,63,41,214,250,247,251,
83,197,104,242,23,82,30,94,204,254,211,83,219,151,120,247,223,21,229,138,86,143,251,195,253,169,226,180,121,11,169,23,
203,249,159,218,106,123,114,239,42,113,124,84,241,197,43,15,150,119,251,83,197,104,242,23,82,35,207,179,55,183,19,83,
219,151,120,24,174,39,249,78,179,215,191,218,158,43,71,144,186,145,60,187,153,125,166,126,220,187,203,12,95,20,3,108,
78,183,215,191,218,158,43,71,144,186,145,86,127,153,240,98,106,123,114,239,35,223,108,80,255,0,73,214,250,247,251,83,
197,104,242,23,82,30,94,204,254,211,83,219,151,121,62,251,98,156,241,42,223,94,255,0,106,120,173,30,66,234,67,203,
217,159,218,106,123,114,239,30,251,98,135,250,78,179,215,191,218,158,43,71,144,186,144,242,246,101,246,154,158,220,187,199,
190,248,168,254,147,173,245,239,246,167,138,81,228,46,164,95,47,230,127,105,169,237,203,188,28,95,20,224,113,42,207,94,
255,0,106,120,173,30,66,234,68,242,246,103,246,154,158,220,187,200,56,182,41,111,227,74,207,94,255,0,106,120,173,30,
66,234,67,203,217,151,218,103,237,203,188,169,197,49,19,199,17,171,63,227,59,218,175,139,82,228,46,164,98,243,188,193,
237,196,79,219,151,121,62,250,226,96,237,137,214,15,36,238,246,169,226,180,121,11,169,25,44,247,50,91,49,19,246,229,
222,6,43,138,126,83,172,245,239,246,167,139,81,228,46,164,60,189,153,125,166,167,183,46,242,195,22,196,191,41,86,122,
247,251,83,197,104,242,23,82,39,151,115,47,180,212,246,229,222,91,223,140,87,135,190,117,131,252,119,251,83,197,104,242,
23,82,50,242,254,104,191,213,84,246,229,222,71,190,216,167,229,58,223,94,255,0,106,120,165,30,66,234,67,203,249,159,
218,106,123,114,239,39,223,92,76,255,0,73,214,255,0,226,31,237,79,21,163,200,93,72,158,95,204,254,211,83,219,151,
121,102,226,184,149,191,140,107,61,123,253,169,226,180,121,11,169,15,47,102,127,105,169,237,203,188,159,125,113,31,202,53,
158,189,254,212,241,90,60,133,212,135,151,179,47,180,212,246,229,222,61,242,196,15,244,141,103,175,127,181,60,86,143,33,
117,34,121,119,50,123,113,53,61,185,119,151,110,33,95,248,253,89,255,0,29,254,213,124,90,143,33,117,34,121,115,49,
251,76,253,185,119,153,69,125,119,227,213,126,189,254,213,60,90,143,33,117,34,249,115,50,251,77,79,110,93,230,102,226,
53,150,222,182,171,215,191,218,158,43,71,144,186,144,242,238,101,246,154,158,220,187,201,24,134,32,217,53,199,95,86,215,
14,98,119,251,84,120,90,13,89,193,117,35,58,123,160,205,41,203,78,24,170,137,255,0,92,187,206,254,25,153,228,49,
26,60,117,140,173,163,147,105,28,230,248,205,29,164,112,112,250,87,85,139,201,210,254,46,21,232,201,112,119,113,123,143,
161,110,123,124,137,203,251,14,125,21,86,140,245,57,53,173,115,201,108,146,234,146,218,153,196,205,57,127,222,106,198,79,
72,122,204,62,163,120,159,123,233,231,164,158,123,110,15,48,183,229,184,239,24,139,140,245,77,109,239,239,58,141,219,238,
81,100,181,227,95,10,244,176,245,62,139,219,110,29,27,240,234,215,23,194,185,211,60,233,29,203,180,60,33,91,32,32,
132,37,199,0,130,228,129,190,246,70,82,225,182,10,20,216,164,166,158,174,182,26,74,104,204,147,74,240,200,216,57,146,
176,169,56,211,139,156,157,146,57,88,76,45,108,93,104,97,232,71,74,114,118,75,141,179,233,179,55,9,200,88,60,116,
212,177,69,87,142,76,205,79,148,157,128,237,191,22,179,176,13,221,205,121,184,194,174,109,81,182,244,105,175,223,95,184,
251,102,39,19,151,239,123,130,141,58,81,85,113,181,21,219,124,31,21,30,36,181,203,107,60,133,86,61,140,213,74,93,
81,137,84,17,123,232,141,198,54,143,32,109,151,121,71,45,195,82,86,140,23,175,95,188,249,86,97,187,108,239,31,45,
42,184,169,37,197,23,162,151,169,91,180,215,118,35,88,225,252,54,171,215,191,218,183,248,173,30,66,234,71,86,243,236,
205,237,196,212,246,229,222,107,186,186,186,247,21,245,126,189,254,213,124,90,143,33,117,34,121,115,50,251,77,79,110,93,
229,125,241,196,7,244,133,103,175,127,181,79,21,163,200,93,72,190,94,204,190,211,83,219,151,121,71,98,88,135,229,10,
191,94,255,0,106,120,173,30,66,234,67,203,185,151,218,106,123,114,239,42,113,60,71,87,241,141,103,175,127,181,60,86,
143,33,117,34,249,119,50,251,77,79,110,93,224,98,88,151,229,26,207,94,255,0,106,120,173,30,66,234,67,203,185,151,
218,106,123,114,239,7,18,196,127,40,214,122,247,251,83,197,104,242,23,82,30,93,204,190,211,83,219,151,121,30,249,226,
95,148,107,61,123,253,170,248,173,30,66,234,68,242,238,101,246,154,158,220,187,203,12,79,17,231,136,214,122,247,251,84,
241,90,60,133,212,139,229,220,203,237,53,61,185,119,150,56,158,35,111,227,10,177,254,59,253,169,226,180,121,11,169,15,
46,230,95,105,169,237,203,188,131,138,98,63,148,107,61,123,253,169,226,180,121,11,169,23,203,249,159,218,106,123,114,239,
43,239,174,38,127,164,170,253,123,253,170,120,173,30,66,234,69,242,246,101,246,154,158,220,187,192,197,113,49,199,17,171,
245,238,246,167,138,209,228,46,164,85,159,230,95,105,169,237,203,188,147,139,226,127,148,170,253,123,189,170,120,165,30,66,
234,70,95,40,51,63,180,212,246,229,222,71,191,56,160,254,147,172,245,238,246,167,138,81,228,46,164,95,148,57,159,218,
170,123,114,239,7,26,197,127,41,213,250,231,123,83,197,40,242,23,82,31,40,179,63,181,84,246,229,222,71,191,120,168,
254,147,172,245,238,246,169,226,116,57,11,169,23,229,30,105,246,170,158,220,187,199,191,152,177,219,223,74,223,94,239,106,
120,157,14,66,234,69,249,71,154,125,170,167,183,46,242,190,253,98,167,250,82,183,215,187,218,175,138,81,228,46,164,98,
247,67,154,125,170,167,183,46,242,14,51,139,126,84,172,245,239,246,167,138,81,228,46,164,99,242,135,51,251,85,79,110,
93,227,223,140,91,242,165,111,175,127,181,60,82,143,33,117,33,242,135,51,251,85,79,110,93,227,223,108,80,157,241,58,
194,127,191,127,181,95,21,163,200,93,72,197,231,217,147,215,227,53,61,185,119,143,125,241,59,255,0,25,86,122,247,251,
83,197,104,242,23,82,39,151,179,47,180,212,246,229,222,61,247,197,63,41,214,122,247,251,83,197,40,242,23,82,30,95,
204,254,211,83,219,151,121,7,22,197,47,252,103,89,235,223,237,87,197,104,242,23,82,15,62,204,254,211,83,219,151,121,
30,251,98,127,148,235,61,123,253,169,226,180,121,11,169,24,249,119,50,251,77,79,110,93,227,223,140,83,242,165,111,254,
33,254,212,241,74,28,133,212,140,190,80,102,159,106,169,237,203,188,123,239,138,126,83,173,255,0,196,63,218,158,41,71,
144,186,145,60,191,153,253,166,167,183,46,241,239,198,43,249,78,183,215,191,218,158,41,71,144,186,144,242,254,103,246,170,
158,220,187,201,24,206,43,203,20,173,255,0,196,63,218,158,41,71,144,186,145,126,80,102,159,106,169,237,203,188,147,139,
226,135,142,39,88,79,253,161,254,212,241,90,60,133,212,137,229,252,205,235,120,170,158,220,187,199,191,24,173,191,141,43,
173,255,0,104,127,181,60,82,135,33,117,34,252,161,205,62,213,83,219,151,121,30,251,98,95,148,107,15,248,239,246,167,
138,209,228,46,164,99,229,236,203,237,53,61,185,119,143,125,177,49,195,19,173,31,227,191,218,158,43,71,144,186,145,86,
125,153,45,152,154,158,220,187,199,190,216,159,229,58,223,94,255,0,106,120,173,30,66,234,67,203,249,159,218,106,123,114,
239,30,252,98,160,127,25,214,255,0,226,31,237,79,21,163,200,93,72,124,160,205,62,213,83,219,151,120,247,227,20,63,
210,149,191,248,135,251,83,197,40,242,23,82,31,40,51,79,181,84,246,229,222,61,248,197,63,41,214,250,247,251,83,197,
104,242,23,82,30,95,204,254,213,83,219,151,121,30,251,226,159,148,171,61,123,253,169,226,180,121,11,169,19,203,217,159,
218,106,123,114,239,7,23,197,63,41,214,122,247,251,83,197,104,242,23,82,30,94,204,254,211,83,219,151,120,247,223,20,
183,241,157,103,175,127,181,60,86,143,33,117,33,229,236,207,237,53,61,185,119,143,125,177,51,253,39,89,235,223,237,79,
21,163,200,93,72,121,123,51,251,77,79,110,93,224,98,216,152,227,137,214,122,247,251,83,197,104,242,23,82,30,94,204,
254,211,83,219,151,120,247,223,20,252,167,88,63,199,127,181,60,86,143,33,117,33,229,236,207,237,53,61,185,119,143,125,
241,81,253,41,91,255,0,136,127,181,60,82,143,33,117,34,252,160,205,62,213,83,219,151,120,56,182,38,120,226,85,158,
189,254,212,241,90,60,133,212,136,243,236,205,237,196,212,246,229,222,61,245,196,255,0,41,214,122,247,251,83,197,104,242,
23,82,30,93,204,190,211,83,219,151,121,62,251,98,124,241,42,207,94,255,0,106,120,173,30,66,234,67,203,217,151,218,
106,123,114,239,30,250,226,118,254,50,172,245,239,246,167,138,209,228,46,164,79,47,102,95,105,169,237,203,188,159,125,49,
50,63,140,106,253,123,253,170,248,173,30,66,234,67,203,185,151,218,106,123,114,239,3,19,196,79,28,70,172,255,0,142,
255,0,106,120,173,30,66,234,68,121,230,98,246,226,103,237,203,188,184,196,241,14,88,141,88,255,0,29,254,213,60,86,
143,33,117,34,172,243,50,91,49,53,61,185,119,147,239,142,33,125,241,10,191,94,255,0,106,120,173,30,66,234,67,203,
185,151,218,106,123,114,239,50,183,17,175,231,136,213,250,247,251,83,197,104,242,23,82,47,151,179,47,180,212,246,229,222,
92,98,85,227,249,253,95,175,127,181,60,86,143,33,117,33,229,236,207,237,85,61,185,119,131,136,215,187,249,253,95,175,
127,181,60,86,143,33,117,32,243,236,205,237,196,212,246,229,222,109,208,230,44,114,138,80,89,93,36,209,131,251,221,65,
47,105,243,157,199,152,174,61,108,179,15,85,125,27,62,53,171,244,59,172,179,119,89,206,95,36,213,119,56,242,102,244,
151,91,214,189,76,235,226,88,101,30,105,193,101,197,240,200,4,24,156,2,243,192,55,235,61,166,220,15,59,88,238,186,
202,53,170,101,245,149,10,206,240,123,31,23,239,133,30,223,49,203,112,91,177,203,167,155,101,176,208,197,83,250,112,229,
119,182,181,198,92,59,30,179,194,91,107,175,66,124,109,148,60,21,49,100,114,66,5,65,22,218,225,0,64,57,236,16,
17,231,64,91,154,0,128,40,2,160,40,11,33,145,96,161,146,62,133,129,56,224,157,20,213,226,177,120,181,21,114,22,
177,227,136,223,67,125,30,49,94,107,23,31,26,204,161,70,91,35,183,222,254,7,219,247,63,81,228,59,139,175,153,211,
213,82,171,105,62,151,161,30,175,57,244,158,54,227,77,135,37,233,207,134,17,125,212,4,93,80,60,232,8,183,145,64,
45,228,84,11,121,16,11,121,20,3,72,238,64,52,142,228,2,222,68,2,195,185,0,210,59,149,3,72,238,64,52,142,
228,4,104,29,200,6,134,247,32,26,27,220,160,26,27,220,128,104,111,114,1,161,189,200,6,134,247,32,26,27,220,128,
104,111,114,1,161,189,200,7,86,222,228,3,171,111,96,64,52,55,176,32,26,27,220,128,104,111,114,1,161,189,200,6,
134,247,32,26,27,220,128,104,111,114,1,161,189,200,6,134,246,4,3,67,123,144,13,13,238,64,52,55,185,0,208,222,
229,64,208,222,229,0,208,222,228,3,67,123,144,13,13,238,64,52,55,185,0,208,222,228,3,67,123,144,13,13,238,64,
52,55,185,80,52,55,185,0,208,59,144,13,35,185,0,210,59,144,19,164,119,40,5,188,138,130,66,128,155,247,160,36,
59,126,40,12,226,75,112,64,122,220,61,158,251,116,97,137,81,74,53,190,138,242,69,126,64,13,99,253,65,121,156,103,
246,108,198,21,35,178,123,125,207,224,125,199,115,159,250,230,227,49,88,74,186,229,66,238,60,214,243,163,213,231,46,131,
192,60,130,118,94,141,31,23,101,10,166,37,80,17,109,208,18,6,232,12,141,80,201,30,215,163,234,56,165,198,42,113,
9,64,211,73,14,196,242,46,189,207,160,31,74,232,115,234,206,52,163,74,63,89,251,191,83,235,123,211,229,212,234,227,
171,99,170,236,165,29,92,206,91,95,170,41,245,156,42,218,249,177,12,78,162,190,87,18,249,222,95,228,31,130,60,194,
203,187,195,80,141,10,81,167,30,4,124,199,61,205,42,230,184,250,216,218,174,238,114,111,161,112,47,82,53,220,235,142,
43,121,212,149,14,5,1,59,32,35,110,228,2,193,0,179,123,144,11,55,185,5,197,130,1,165,189,200,5,135,114,1,
96,128,89,189,200,8,210,222,228,3,75,123,144,13,45,236,8,6,150,247,32,184,208,222,228,3,67,123,144,17,161,189,
200,6,134,247,32,29,91,123,144,13,13,238,64,52,55,185,0,208,206,192,128,104,111,114,1,161,189,129,0,208,222,192,
128,104,111,114,2,116,55,176,122,16,13,13,238,64,52,55,176,41,96,52,54,252,149,3,67,123,2,150,3,75,123,2,
88,13,45,236,9,96,52,55,176,42,6,134,246,5,44,8,208,222,192,173,128,208,222,192,128,104,111,114,1,161,189,129,
1,58,27,216,16,13,13,236,9,96,70,134,246,4,176,26,27,216,61,8,6,134,246,4,3,67,123,2,1,161,189,129,
1,58,27,216,20,176,26,91,216,21,3,75,123,2,1,165,189,129,0,210,222,228,4,216,32,27,32,27,119,32,6,193,
1,93,64,57,64,119,114,166,32,234,108,211,76,192,235,50,115,212,188,118,223,135,210,2,234,243,138,10,166,26,79,134,
58,207,119,189,206,103,60,22,121,74,9,249,181,124,199,235,214,186,154,71,47,52,208,140,63,55,86,211,177,161,177,151,
245,172,3,144,112,189,190,146,182,101,181,188,54,26,18,123,118,117,28,61,219,229,171,46,206,177,20,96,173,22,244,151,
68,181,156,82,187,3,201,50,188,184,170,66,56,33,8,226,16,19,100,4,32,38,227,181,0,64,57,32,28,16,4,0,
121,208,22,1,70,100,88,92,21,12,209,239,229,63,254,131,40,143,252,241,255,0,152,229,231,41,255,0,239,19,232,248,
35,237,24,215,255,0,219,154,31,214,191,255,0,164,143,27,171,101,233,79,137,17,171,116,5,117,32,39,82,1,169,0,
212,128,106,64,53,32,26,144,13,72,6,164,3,82,1,169,0,212,128,106,64,53,32,26,144,13,72,6,164,3,82,1,
169,0,212,128,106,64,53,32,26,144,13,72,6,164,3,82,1,169,0,212,128,106,64,53,32,26,144,13,72,6,164,3,
82,1,169,0,212,128,106,64,53,32,26,144,13,72,6,164,3,82,1,169,0,212,128,106,64,53,32,26,144,13,72,6,
164,3,82,1,169,0,212,128,106,64,53,32,26,144,13,72,12,204,114,128,246,121,81,215,202,121,134,223,213,127,248,220,
188,222,115,254,42,135,239,133,31,109,222,213,255,0,232,57,170,230,127,130,71,207,219,187,60,203,208,159,28,182,160,70,
202,152,178,133,8,70,246,64,88,14,229,10,100,3,109,144,205,35,220,116,121,127,4,199,47,195,168,111,212,229,231,51,
239,165,71,167,184,251,62,244,235,248,25,151,244,47,116,143,32,28,4,44,242,5,233,184,79,135,20,47,229,117,72,64,
121,64,78,191,42,1,175,202,128,107,242,160,26,252,168,6,191,42,1,175,202,128,107,242,160,26,252,168,6,191,42,1,
175,202,128,107,242,160,26,252,168,6,191,42,1,175,202,128,107,242,160,26,252,168,6,191,42,1,175,202,128,107,242,160,
26,252,168,6,191,42,1,175,202,128,107,242,160,26,252,168,6,191,42,1,175,202,128,107,242,160,26,252,168,6,191,42,
1,175,202,128,107,242,160,26,252,168,6,191,42,1,175,202,128,107,242,160,26,252,168,6,191,42,1,175,202,128,107,242,
160,26,252,168,6,191,42,1,175,202,128,107,242,160,26,252,168,6,191,42,1,175,202,128,107,242,160,26,252,168,6,191,
42,1,175,202,128,107,242,160,26,252,168,6,191,42,1,175,202,128,107,242,160,41,170,229,64,117,114,249,182,105,195,111,
248,203,62,181,194,204,127,194,212,232,103,166,220,107,255,0,215,48,119,244,145,54,115,254,217,234,160,118,199,31,234,174,
38,71,254,18,61,47,222,122,61,244,215,255,0,80,85,254,152,126,19,204,21,219,159,57,101,8,183,106,166,36,115,84,
131,200,128,29,148,4,93,80,44,128,159,42,2,121,160,33,0,242,40,9,84,168,158,11,18,150,67,52,123,217,205,186,
11,160,255,0,180,15,252,199,175,57,75,255,0,119,159,71,193,31,104,199,106,222,235,15,253,127,243,153,226,239,183,21,
233,79,137,21,46,64,64,40,9,213,222,128,106,239,64,53,119,160,26,187,208,13,93,232,6,174,244,3,87,122,1,171,
189,0,213,222,128,106,239,64,53,119,160,26,187,208,13,93,232,6,174,244,3,87,122,1,171,189,0,213,222,128,106,239,
64,53,119,160,26,187,208,13,93,232,6,174,244,3,87,122,1,171,189,0,213,222,128,106,239,64,53,119,160,26,187,208,
13,93,232,6,174,244,3,87,122,1,171,189,0,213,222,128,106,239,64,53,119,160,26,187,208,13,93,232,6,174,244,3,
87,122,1,171,189,0,213,222,128,106,239,64,53,119,160,26,187,208,13,93,232,6,174,244,3,87,122,1,171,189,0,213,
222,128,106,239,64,53,119,160,26,187,208,13,93,232,6,174,244,3,87,122,3,35,92,160,61,190,78,55,202,121,134,255,
0,213,255,0,248,220,188,222,117,254,42,135,239,133,31,111,222,207,255,0,97,205,58,31,224,145,224,90,118,22,94,128,
248,235,216,137,33,83,6,138,144,134,34,200,82,64,217,10,139,129,101,137,177,35,220,244,121,189,14,57,111,234,27,245,
57,121,220,247,233,209,233,238,62,209,189,74,254,207,152,255,0,66,247,72,240,236,39,170,111,145,122,115,225,36,147,178,
160,168,40,9,186,1,116,2,232,5,208,11,160,23,64,46,128,93,0,186,1,116,2,232,5,208,11,160,23,64,46,128,
93,0,186,1,116,2,232,5,208,11,160,23,64,46,128,93,0,186,1,116,2,232,5,208,11,160,23,64,46,128,93,0,
186,1,116,2,232,5,208,11,160,23,64,46,128,93,0,186,1,116,2,232,5,208,11,160,23,64,46,128,93,0,186,1,
116,2,232,5,208,11,160,23,64,46,128,173,236,84,7,87,47,92,230,172,54,223,140,179,235,92,44,199,252,53,78,134,
122,93,199,127,239,152,63,251,145,247,155,157,32,27,103,169,199,252,168,255,0,85,112,242,63,240,139,165,251,207,77,190,
162,182,232,42,127,76,61,199,152,191,98,238,15,155,178,174,217,82,21,238,178,166,33,64,13,213,4,32,30,80,128,176,
8,9,80,14,8,8,37,0,8,84,72,178,25,34,121,44,89,154,61,221,77,254,2,232,79,253,71,255,0,145,235,206,
211,255,0,221,231,209,240,71,217,113,203,255,0,183,120,127,235,255,0,156,207,19,171,110,43,210,159,20,100,19,222,128,
139,160,38,253,234,1,126,244,2,253,232,5,251,208,11,247,160,23,239,64,47,222,128,95,189,0,191,122,1,126,244,2,
253,232,5,251,208,11,247,160,23,239,64,47,222,128,95,189,0,191,122,1,126,244,2,253,232,5,251,208,11,247,160,23,
239,64,47,222,128,95,189,0,191,122,1,126,244,2,253,232,5,251,208,11,247,160,23,239,64,47,222,128,95,189,0,191,
122,1,126,244,2,253,232,5,251,208,11,247,160,23,239,64,47,222,128,95,189,0,191,122,1,126,244,2,253,232,5,251,
208,11,247,160,23,239,64,47,222,128,95,189,0,191,122,1,126,244,2,253,232,5,251,208,11,247,160,23,239,64,69,213,
6,70,59,117,1,238,50,105,39,40,102,47,238,207,254,91,151,155,206,127,197,80,233,248,163,237,155,219,95,200,57,165,
185,47,240,72,240,108,22,0,175,64,124,133,108,70,69,76,90,32,161,137,8,11,14,42,51,36,79,37,25,154,61,199,
71,155,81,227,151,254,161,191,83,151,157,207,126,149,30,158,227,236,251,212,187,80,204,127,161,123,164,120,70,191,196,109,
187,23,167,62,20,65,113,84,132,92,160,26,144,13,72,6,164,3,82,1,169,0,212,128,106,64,53,32,26,144,13,72,
6,164,3,82,1,169,0,212,128,106,64,53,32,26,144,13,72,6,164,3,82,1,169,0,212,128,106,64,53,32,26,144,
13,72,6,164,3,82,1,169,0,212,128,106,64,53,32,26,144,13,72,6,164,3,82,1,169,0,212,128,106,64,53,32,
26,144,13,72,6,164,3,82,1,169,0,212,128,106,64,53,32,26,144,13,72,6,164,3,82,1,169,0,212,128,106,64,
69,238,84,7,103,46,59,255,0,154,240,207,251,75,62,181,195,204,127,194,212,232,103,167,220,103,254,251,131,255,0,185,
19,115,164,47,254,188,159,251,168,255,0,85,112,178,47,240,145,233,103,165,223,87,255,0,228,53,127,166,30,227,204,46,
224,249,185,5,83,18,57,170,98,66,0,128,88,219,100,0,3,110,72,9,243,32,36,30,228,3,100,40,239,64,57,168,
9,228,161,145,35,130,134,104,247,117,118,248,6,161,254,255,0,255,0,200,245,231,41,127,238,243,232,248,35,237,56,235,
124,221,97,191,175,254,115,60,45,246,94,152,248,139,218,66,16,139,246,32,23,40,5,202,1,114,128,92,160,23,40,5,
202,1,114,128,92,160,23,40,5,202,1,114,128,92,160,23,40,5,202,1,114,128,92,160,23,40,5,202,1,114,128,92,
160,23,40,5,202,1,114,128,92,160,23,40,5,202,1,114,128,92,160,23,40,5,202,1,114,128,92,160,23,40,5,202,
1,114,128,92,160,23,40,5,202,1,114,128,92,160,23,40,5,202,1,114,128,92,160,23,40,5,202,1,114,128,92,160,
23,40,5,202,1,114,128,92,160,23,40,5,202,1,114,128,150,187,154,128,247,185,32,223,39,102,31,238,207,254,91,151,
154,206,127,197,80,253,240,163,237,251,217,255,0,236,57,162,230,127,130,71,133,103,1,228,94,128,248,253,181,35,34,166,
44,131,126,40,98,69,144,164,219,126,40,100,79,43,40,102,143,111,209,232,62,5,141,255,0,112,223,169,203,206,231,159,
78,143,79,113,246,77,234,215,240,51,31,232,94,233,30,5,166,204,30,69,233,207,133,141,92,144,131,87,114,2,53,119,
21,64,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,
80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,
0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,
13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,
213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,
93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,213,220,80,13,93,197,0,190,
234,92,29,140,179,190,110,195,7,253,75,62,181,194,204,127,194,212,232,103,168,220,90,190,123,131,95,245,34,111,116,133,
255,0,215,181,31,221,71,250,171,135,145,255,0,132,143,75,247,158,143,125,79,255,0,144,213,254,152,126,19,204,242,226,
187,131,231,12,131,197,83,18,188,208,131,146,16,114,84,19,193,0,64,57,246,32,8,9,80,183,30,117,64,80,164,168,
84,72,28,148,102,200,158,234,179,255,0,220,61,8,255,0,159,255,0,228,122,243,180,191,247,121,244,124,17,246,124,119,
255,0,215,120,111,235,255,0,156,207,11,200,47,72,124,73,237,32,240,84,132,93,1,40,2,0,128,32,8,2,0,128,
32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,
2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,2,10,2,46,160,61,
254,69,31,252,155,152,191,187,255,0,241,185,121,172,235,252,85,14,159,138,62,225,189,154,255,0,208,179,79,233,127,130,
71,136,111,197,30,69,232,15,144,219,82,44,64,84,193,162,8,217,12,108,2,2,121,168,102,139,1,117,25,156,81,238,
58,62,22,161,198,207,252,150,254,171,151,157,207,62,157,30,158,227,236,219,214,43,97,243,31,233,94,233,31,60,31,20,
121,23,168,62,14,73,30,117,72,87,154,128,155,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,
92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,
192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,
11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,
183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,
119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,122,92,11,119,165,192,183,
122,92,11,119,165,192,183,122,92,11,119,165,192,217,1,216,203,31,253,97,134,127,218,89,245,174,22,101,254,22,167,67,
61,70,226,157,179,220,31,253,200,157,14,144,71,255,0,62,84,31,249,113,254,170,225,228,127,225,35,210,253,231,162,223,
83,255,0,228,53,127,166,31,132,243,43,184,62,112,202,145,186,166,44,169,8,2,164,36,246,32,35,110,72,2,2,220,
148,2,215,84,164,249,20,4,20,3,154,20,158,74,25,34,227,130,140,217,19,220,86,255,0,251,138,160,254,255,0,253,
111,94,118,151,254,239,62,143,130,62,203,143,255,0,250,247,11,253,127,243,153,225,127,7,138,244,167,196,222,210,57,33,
8,64,44,123,84,184,22,61,169,112,44,123,82,224,88,246,165,192,177,237,75,129,99,218,151,2,199,181,46,5,143,106,
92,11,30,212,184,22,61,169,112,44,123,82,224,88,246,165,192,177,237,75,129,99,218,151,2,199,181,46,5,143,106,92,
11,30,212,184,22,61,169,112,44,123,82,224,88,246,165,192,177,237,75,129,99,218,151,2,199,181,46,5,143,106,92,11,
30,212,184,22,61,169,112,44,123,82,224,88,246,165,192,177,237,75,129,99,218,151,2,199,181,46,5,143,106,92,11,30,
212,184,22,61,169,112,44,123,82,224,88,246,165,192,177,237,75,129,99,218,151,2,199,181,46,5,143,106,92,11,30,212,
184,22,61,169,112,44,123,82,224,88,246,165,192,177,237,75,129,99,218,151,2,199,181,46,5,143,106,92,11,30,212,184,
22,61,169,112,44,123,82,224,88,246,165,192,177,237,75,129,99,218,151,4,27,160,32,32,62,129,145,73,25,59,48,143,
249,103,255,0,45,203,205,103,63,226,168,116,252,81,246,237,237,29,178,60,211,250,95,224,145,226,91,241,66,239,207,146,
240,34,252,149,53,178,167,138,24,145,178,2,124,136,100,139,2,177,102,216,158,235,163,253,240,252,111,251,150,254,171,151,
157,207,62,157,30,158,227,236,251,214,43,225,179,31,233,95,134,71,206,135,0,23,169,62,8,9,66,21,4,160,37,80,
16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,
1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,
64,16,4,4,142,244,7,95,44,255,0,245,126,27,255,0,104,111,214,184,57,143,248,90,157,12,244,251,140,255,0,223,
48,127,215,19,127,63,27,231,154,130,127,171,143,245,87,19,36,255,0,9,30,151,239,61,6,250,14,251,160,170,255,0,
150,31,132,243,124,151,110,124,240,131,192,170,98,202,249,149,32,65,96,120,89,66,16,124,138,148,88,246,168,11,42,66,
71,157,10,45,116,4,40,9,66,133,12,145,145,190,85,139,54,192,247,53,195,255,0,208,77,15,116,255,0,254,71,175,
59,71,255,0,119,159,71,193,31,103,204,35,255,0,219,204,55,245,175,199,51,193,111,109,151,165,62,33,45,164,115,84,
132,30,40,5,138,1,98,128,88,160,22,40,5,138,1,98,128,88,160,22,40,5,138,1,98,128,88,160,22,40,5,138,
1,98,128,88,160,22,40,5,138,1,98,128,88,160,22,40,5,138,1,98,128,88,160,22,40,5,138,1,98,128,88,160,
22,40,5,138,1,98,128,88,160,22,40,5,138,1,98,128,88,160,22,40,5,138,1,98,128,88,160,22,40,5,138,1,
98,128,88,160,22,40,5,138,1,98,128,88,160,22,40,5,138,1,98,128,88,160,22,40,5,138,1,98,128,29,144,16,
20,41,244,28,138,219,228,204,193,249,135,255,0,45,203,205,103,79,251,85,15,223,10,62,223,189,156,111,145,102,125,15,
240,72,241,45,248,163,200,187,227,228,111,98,45,201,100,96,202,148,49,100,111,116,4,241,67,36,88,44,89,182,40,247,
93,30,255,0,1,198,198,255,0,189,55,245,92,188,238,121,244,232,244,247,31,102,222,179,252,62,98,191,149,123,164,124,
239,240,64,29,139,212,159,4,42,229,72,64,64,74,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,
8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,
0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,37,168,14,198,88,105,118,112,195,5,255,0,156,53,
112,115,45,88,90,157,12,245,27,138,87,207,112,107,249,226,111,231,246,145,158,170,45,202,56,255,0,85,113,50,71,253,
146,61,47,222,122,29,244,149,183,65,85,127,44,63,9,230,185,118,46,220,249,203,32,133,108,66,10,160,30,10,16,139,
33,2,160,131,222,160,45,178,165,37,1,8,66,80,168,40,82,84,50,46,206,42,51,108,15,125,135,197,239,231,67,149,
56,124,23,117,69,28,165,193,131,137,177,214,61,32,159,66,243,53,229,226,217,156,106,203,100,151,232,125,187,42,162,243,
205,195,213,192,209,215,82,132,155,75,161,233,174,180,223,81,243,251,109,178,245,7,194,95,25,22,178,16,139,110,128,91,
189,1,54,239,64,45,222,128,91,189,0,183,122,1,110,244,2,221,232,5,187,208,11,119,160,22,239,64,45,222,128,91,
189,1,22,239,64,45,222,128,91,189,0,183,122,1,110,244,2,221,232,5,187,208,11,119,160,22,239,64,45,222,128,91,
189,0,183,122,1,110,244,2,221,232,5,187,208,11,119,160,22,239,64,45,222,128,91,189,0,183,122,1,110,244,2,221,
232,5,187,208,11,119,160,22,239,64,45,222,128,91,189,0,183,122,1,110,244,2,221,232,5,187,208,11,119,160,22,239,
64,45,222,128,91,189,0,183,122,1,110,244,2,221,232,5,187,208,11,119,160,38,221,232,8,183,122,2,8,239,64,84,
13,247,67,36,125,47,2,167,56,31,68,152,134,33,61,217,45,115,79,86,57,217,195,75,63,105,94,87,25,63,26,204,
97,78,59,35,183,222,207,190,110,103,14,242,61,198,226,113,117,149,165,93,61,30,134,180,99,215,173,244,30,7,110,197,
232,209,241,137,171,106,32,155,5,145,161,148,36,170,98,57,168,82,108,134,72,184,88,51,124,15,103,209,221,68,126,251,
86,225,242,19,106,152,54,253,18,111,244,31,161,116,57,237,55,224,225,85,125,86,125,107,122,172,84,60,115,17,130,169,
178,172,61,215,191,99,236,60,94,35,71,38,27,138,212,80,76,8,124,50,22,30,254,195,231,22,43,208,80,172,171,83,
141,72,236,104,248,254,111,150,212,203,49,149,112,117,86,184,73,174,231,235,90,205,66,183,29,105,8,9,64,16,4,1,
0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,
16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,
4,142,212,7,168,200,152,123,235,115,149,60,128,94,58,107,204,243,217,109,154,60,228,174,167,59,174,169,97,100,184,101,
168,250,38,246,57,84,241,217,237,42,137,121,180,175,55,238,75,214,217,167,155,235,153,95,157,43,166,141,218,163,107,196,
77,61,161,162,223,88,43,110,87,69,210,194,194,47,110,222,179,129,187,204,198,56,252,247,17,86,14,241,79,69,127,181,
91,223,115,139,201,118,7,141,10,144,169,226,128,42,64,6,202,2,8,223,130,0,128,178,160,114,80,13,144,4,3,146,
20,4,42,46,211,201,98,205,144,103,115,44,102,41,50,246,47,215,22,153,41,165,1,179,198,56,145,200,142,241,254,203,
174,204,112,11,23,75,71,100,150,195,218,238,51,117,179,220,246,55,194,218,244,167,170,107,155,129,174,117,193,199,173,29,
252,103,40,67,138,180,227,89,90,104,167,130,111,24,192,29,164,95,158,146,120,126,105,181,151,93,131,205,165,135,126,47,
140,77,53,195,223,222,123,45,210,111,127,75,56,79,54,220,228,227,56,79,91,133,237,175,135,70,251,31,28,93,172,246,
30,74,108,23,24,134,83,20,184,85,99,94,56,142,165,199,233,1,119,113,198,80,146,210,83,93,104,249,109,125,204,230,
212,42,58,117,48,181,19,95,200,223,185,52,97,56,86,42,15,241,93,103,168,127,177,101,227,84,121,107,173,26,124,131,
153,253,154,167,177,46,226,70,21,138,254,75,172,245,15,246,39,141,81,229,174,180,60,129,153,253,154,167,177,46,225,239,
94,43,249,46,179,212,63,216,158,53,71,150,186,208,242,14,101,246,106,158,196,187,136,247,175,22,252,149,91,234,31,236,
79,26,163,203,93,104,190,64,204,254,205,83,216,151,112,247,175,22,252,149,89,234,31,236,79,26,163,203,93,104,121,3,
51,251,53,79,98,93,195,222,188,91,242,85,103,168,127,177,60,106,143,45,117,162,121,3,51,251,53,79,98,93,196,251,
215,138,159,232,186,207,80,255,0,98,120,213,30,90,235,69,242,6,103,246,106,158,196,187,135,189,88,183,228,186,223,80,
255,0,98,158,53,71,150,186,208,242,6,103,246,106,158,196,187,135,189,88,183,228,186,223,80,255,0,98,120,221,30,90,
235,67,200,25,159,217,170,123,18,238,39,222,172,87,242,93,111,168,127,177,60,106,143,45,117,161,228,12,207,236,213,61,
137,119,15,122,177,95,201,117,190,161,254,196,241,170,60,181,214,135,144,51,63,179,84,246,37,220,71,189,88,175,228,186,
207,80,255,0,98,120,213,30,90,235,67,200,25,151,217,170,123,18,238,7,10,197,127,37,214,122,135,251,21,241,170,60,
181,214,135,144,51,47,179,84,246,37,220,71,189,88,183,228,186,207,80,255,0,98,120,221,30,90,235,67,200,25,151,217,
170,123,18,238,30,244,226,223,146,235,125,67,253,138,120,221,30,90,235,69,242,6,101,246,106,158,196,187,137,24,62,48,
227,102,225,53,199,254,238,255,0,98,143,25,65,125,117,214,140,214,231,115,73,106,88,90,158,196,187,140,227,45,230,39,
11,140,14,188,255,0,128,229,135,148,48,222,145,117,156,133,185,44,231,236,149,61,150,85,217,123,48,48,217,216,45,120,
63,220,59,216,175,143,225,253,34,235,49,123,148,206,23,250,74,158,195,37,153,123,31,121,179,112,106,226,127,185,114,143,
48,195,173,181,23,89,156,55,37,156,203,102,18,167,176,204,199,41,102,144,119,203,216,151,254,29,202,121,71,13,233,23,
89,126,72,231,63,100,159,178,62,228,243,64,27,229,252,68,121,96,42,121,75,11,233,23,89,146,220,118,116,246,97,42,
123,38,9,114,246,63,15,239,152,53,115,124,176,59,216,179,142,63,15,45,149,23,89,174,166,228,243,138,127,75,9,83,
216,127,4,97,56,70,50,63,162,43,189,67,253,139,63,27,161,203,93,104,227,61,206,230,159,101,169,236,75,184,123,211,
140,254,73,174,245,15,246,39,141,208,229,174,180,79,147,217,167,217,106,123,18,238,30,244,227,63,146,107,189,67,253,137,
227,116,57,107,173,19,228,246,105,246,90,158,196,187,136,247,167,24,252,147,91,234,31,236,79,27,161,203,93,104,124,159,
205,62,203,83,216,151,112,247,167,25,252,147,91,234,31,236,87,198,232,114,215,90,31,39,243,79,178,212,246,37,220,61,
234,198,63,36,214,250,135,251,19,198,168,114,215,90,39,201,252,211,236,181,61,137,119,17,239,86,49,249,38,183,212,63,
216,158,53,67,150,186,208,249,63,154,125,150,167,177,46,226,125,234,198,127,36,214,250,135,251,19,198,232,114,215,90,31,
39,243,79,178,212,246,37,220,71,189,88,199,228,154,223,80,255,0,98,120,213,14,90,235,68,242,6,103,246,106,158,196,
187,135,189,88,199,228,154,223,80,255,0,98,120,213,14,90,235,69,242,6,103,246,106,158,196,187,135,189,120,191,60,42,
179,212,63,216,158,53,71,150,186,209,60,129,153,253,154,167,177,46,225,239,94,49,203,10,172,245,15,246,39,141,80,229,
174,180,60,129,153,253,154,167,177,46,225,239,86,51,249,38,183,212,63,216,158,55,67,150,186,209,126,79,230,159,101,169,
236,75,184,159,122,177,159,201,53,190,161,254,196,241,186,28,181,214,135,201,252,211,236,181,61,137,119,15,122,177,159,201,
53,190,161,254,196,241,186,28,181,214,135,201,252,211,236,181,61,137,119,17,239,86,51,249,38,183,212,63,216,158,55,67,
150,186,208,249,63,154,125,150,167,177,46,226,125,233,198,127,36,87,122,135,251,19,198,232,114,215,90,31,39,243,79,178,
212,246,37,220,61,233,198,127,36,86,250,135,251,19,198,232,114,215,90,31,39,243,79,178,212,246,37,220,61,233,198,191,
36,87,122,135,251,19,198,232,114,215,90,47,201,236,211,236,181,61,137,119,15,122,49,175,200,245,222,161,254,197,60,110,
135,45,117,161,242,123,53,251,45,79,98,93,192,225,56,200,227,132,86,250,135,251,21,241,186,28,181,214,131,220,254,104,
191,210,212,246,37,220,61,234,198,127,36,214,250,135,251,19,198,232,114,215,90,39,201,252,211,236,181,61,137,119,17,239,
86,51,249,34,183,212,63,216,158,55,67,150,186,208,249,63,154,125,150,167,177,46,226,222,244,227,63,146,107,125,67,253,
137,227,116,57,107,173,23,228,246,105,246,90,158,196,187,136,247,167,25,252,145,93,234,31,236,79,27,161,203,93,104,124,
159,205,62,203,83,216,151,112,247,167,25,63,209,21,222,161,254,197,60,110,135,45,117,160,183,61,154,63,244,181,61,137,
119,19,239,70,51,249,34,187,212,63,216,158,55,67,150,186,208,249,61,154,125,150,167,177,46,225,239,78,51,249,38,187,
212,63,216,158,55,67,150,186,208,249,63,153,253,150,167,177,46,225,239,70,51,249,34,187,255,0,14,255,0,98,120,221,
14,90,235,67,228,246,105,246,90,158,196,187,135,189,24,201,225,132,87,122,135,251,19,198,232,114,215,90,47,201,236,211,
236,181,61,137,119,3,132,99,3,250,38,187,212,63,216,158,55,67,150,186,208,249,61,154,125,150,167,177,46,224,48,172,
95,242,77,111,168,127,177,60,110,143,45,117,162,124,159,204,254,205,83,216,151,112,247,171,24,229,132,215,122,135,251,19,
198,232,242,215,90,31,39,243,63,178,212,246,37,220,90,60,23,26,150,81,27,48,138,210,227,192,117,14,246,41,44,101,
8,171,185,174,180,103,75,115,121,173,73,40,67,11,81,183,252,146,238,61,126,93,232,242,119,204,43,179,0,109,61,60,
126,49,167,46,241,157,249,199,131,71,211,228,93,38,59,60,138,94,15,13,173,190,30,238,54,125,63,114,219,213,215,156,
150,47,59,254,29,56,235,208,190,183,253,79,100,87,30,187,190,99,30,115,204,45,196,167,142,134,143,106,42,127,138,64,
176,123,184,94,220,128,27,5,150,85,130,116,83,169,63,164,251,63,124,38,173,222,238,158,57,132,227,131,194,234,161,79,
103,59,217,123,113,37,170,61,103,143,46,230,187,196,143,151,78,87,32,149,77,77,148,37,82,18,20,42,38,251,161,146,
101,175,186,196,216,153,181,135,214,77,69,137,195,85,79,38,137,99,118,166,187,191,216,180,215,165,26,144,112,146,212,206,
215,42,199,213,193,98,169,226,40,74,210,139,186,127,190,7,177,159,64,196,176,42,12,237,135,55,17,162,145,148,216,147,
26,3,154,120,30,231,119,118,57,121,188,62,50,166,91,63,5,81,94,15,247,171,226,143,181,103,59,154,193,238,219,10,
177,216,73,42,120,152,171,59,251,165,205,201,146,224,212,207,13,93,149,49,250,9,11,102,194,170,28,7,225,196,222,177,
167,206,213,232,168,230,120,106,171,205,154,245,234,247,159,25,204,183,13,158,101,242,106,182,22,77,113,197,105,46,184,220,
210,56,38,47,249,42,184,255,0,221,223,236,91,188,114,135,45,117,163,172,249,59,154,125,150,167,177,46,226,61,230,198,
63,36,215,127,225,223,236,79,27,163,203,93,104,124,158,205,62,203,83,216,151,112,247,151,25,227,239,69,119,168,127,177,
60,110,135,164,93,104,124,158,205,62,203,83,216,151,113,30,243,99,55,254,40,174,245,15,246,39,141,208,229,174,180,79,
147,217,167,217,106,123,18,238,36,96,184,215,228,138,239,252,59,253,137,227,148,61,34,235,70,75,115,185,163,255,0,75,
83,216,151,113,62,242,99,71,250,30,187,212,63,216,158,57,67,210,46,180,62,78,102,191,101,169,236,75,184,200,220,189,
143,59,226,224,152,129,31,220,59,216,177,241,236,63,164,93,104,216,183,51,155,61,152,90,158,195,238,7,47,99,237,227,
130,98,3,252,7,123,19,199,176,254,145,117,161,242,103,54,251,37,79,97,247,18,50,246,60,70,216,45,127,168,119,177,
60,123,15,233,23,90,47,201,124,223,236,149,61,135,220,67,178,254,56,223,141,130,215,143,44,14,246,43,227,180,61,34,
235,70,63,38,115,111,178,84,246,37,220,87,222,60,103,242,69,119,168,119,177,60,118,135,164,93,104,143,115,89,183,217,
106,123,18,238,35,222,76,104,236,48,122,243,254,3,189,138,248,229,15,72,186,209,143,201,188,217,255,0,165,169,236,75,
184,159,120,49,223,200,181,254,161,222,197,60,119,15,233,23,90,51,249,49,155,253,146,167,177,46,226,126,231,177,227,195,
5,175,63,224,59,216,167,143,97,253,34,235,69,249,47,155,253,146,167,176,251,139,12,181,152,79,12,14,191,212,59,216,
158,63,135,95,230,46,178,173,202,231,15,102,18,167,176,203,12,173,153,15,244,13,127,169,114,158,80,195,122,69,214,103,
242,75,57,251,37,79,101,131,149,243,24,227,129,98,30,161,201,229,12,55,164,93,100,249,37,156,253,146,167,178,204,110,
203,152,251,126,54,9,94,63,193,119,177,95,30,195,250,69,214,98,247,43,156,45,184,74,158,195,238,42,112,12,115,242,
53,119,168,119,177,95,29,195,250,69,214,140,94,230,51,101,254,146,167,177,46,226,167,4,198,199,28,30,187,212,59,216,
175,142,80,244,139,173,24,61,205,230,171,253,45,79,98,93,196,123,203,141,126,71,174,245,15,246,39,142,80,244,139,173,
19,228,230,107,246,90,158,196,187,136,56,62,48,56,225,53,222,161,254,197,124,110,143,45,117,163,23,185,252,209,127,165,
169,236,75,184,123,207,139,254,73,174,245,15,246,39,141,81,229,174,180,79,147,249,159,217,106,123,18,238,30,244,98,255,
0,146,107,189,67,253,137,227,116,121,107,173,23,228,254,103,246,90,158,196,187,135,189,24,191,228,154,239,80,255,0,98,
120,221,30,90,235,68,249,63,153,253,150,167,177,46,225,239,62,49,249,34,187,212,63,216,158,55,67,150,186,208,249,63,
153,253,150,167,177,46,225,239,62,49,249,34,187,212,63,216,158,55,67,150,186,208,249,63,153,253,150,167,177,46,225,239,
62,49,249,34,187,212,63,216,158,55,67,150,186,208,242,6,103,246,90,158,196,187,136,247,163,23,252,147,91,234,31,236,
87,198,168,114,215,90,30,64,204,254,203,83,216,151,112,247,163,23,252,147,91,234,31,236,79,26,161,203,93,104,158,64,
204,254,203,83,216,151,112,247,167,23,252,149,91,234,31,236,79,26,163,203,93,104,121,7,51,251,53,79,98,93,195,222,
156,95,242,77,111,168,127,177,60,106,143,45,117,161,228,28,207,236,213,61,137,119,15,122,113,127,201,53,190,161,254,196,
241,170,60,181,214,135,144,51,63,179,84,246,37,220,61,232,197,255,0,37,86,122,135,251,19,198,168,242,215,90,30,65,
204,254,205,83,216,151,112,247,167,23,252,149,89,234,31,236,79,26,163,203,93,104,121,3,51,251,53,79,98,93,195,222,
140,95,242,77,111,168,127,177,60,106,135,45,117,161,228,28,207,236,181,61,137,119,15,122,49,143,201,53,190,161,254,196,
241,170,28,181,214,135,144,51,63,178,212,246,37,220,61,232,198,63,36,214,250,135,251,20,241,170,28,181,214,135,144,51,
63,178,212,246,37,220,61,232,198,63,36,214,250,135,251,21,241,170,28,181,214,135,144,51,63,178,212,246,37,220,61,232,
198,63,36,214,250,135,251,19,198,168,114,215,90,30,65,204,254,203,83,216,151,112,247,163,24,252,147,91,234,31,236,79,
26,161,203,93,104,121,3,51,251,45,79,98,93,195,222,140,99,242,77,111,168,127,177,60,106,135,45,117,161,228,12,207,
236,181,61,137,119,15,122,49,143,201,53,190,161,254,196,241,170,28,181,214,135,144,51,63,178,212,246,37,220,61,232,197,
255,0,36,214,250,135,251,19,198,168,114,215,90,30,64,204,254,203,83,216,151,112,247,167,23,252,147,91,234,31,236,79,
26,163,203,93,104,121,7,51,251,45,79,98,93,195,222,156,95,242,77,111,168,127,177,60,106,143,45,117,161,228,28,207,
236,213,61,137,119,15,122,113,126,120,85,103,168,127,177,60,106,143,45,117,161,228,28,207,236,213,61,137,119,17,239,86,
45,249,42,179,212,191,216,158,53,71,150,186,209,60,133,153,125,154,126,196,187,137,247,167,23,252,147,91,234,31,236,79,
26,163,203,93,104,190,65,204,254,205,83,216,151,112,247,167,23,252,147,91,234,31,236,79,26,163,203,93,104,121,3,51,
251,45,79,98,93,195,222,140,95,242,85,111,168,127,177,79,26,163,203,93,104,190,64,204,254,203,83,216,151,113,62,244,
98,220,240,170,207,80,255,0,98,120,213,30,90,235,68,242,14,101,246,106,158,196,187,137,247,163,21,252,151,91,234,31,
236,87,198,168,242,215,90,30,65,204,254,205,83,216,151,112,247,163,21,252,151,91,234,31,236,79,26,163,203,93,104,121,
7,51,251,53,79,98,93,195,222,140,84,127,69,214,250,135,251,19,198,168,242,215,90,30,65,204,254,205,83,216,151,112,
24,78,40,77,189,235,173,245,15,246,39,141,81,229,174,180,60,131,153,253,154,167,177,46,227,179,133,100,188,127,18,115,
72,160,146,154,34,119,154,164,104,3,204,119,62,96,184,120,140,219,13,69,125,43,190,37,172,244,57,62,247,153,230,103,
56,165,65,211,131,250,211,243,87,83,214,250,18,61,14,41,91,134,228,124,1,248,54,19,48,155,19,156,125,246,109,174,
207,237,30,195,216,222,92,87,83,135,165,87,51,172,171,214,86,130,216,191,125,172,250,38,111,152,96,55,13,150,203,42,
203,103,167,138,154,243,165,194,185,223,19,228,71,131,107,231,249,208,185,59,155,247,146,189,65,240,134,219,214,203,33,1,
236,84,196,132,4,91,189,0,28,16,5,72,73,243,32,22,88,148,158,74,130,10,16,114,64,71,20,4,242,66,162,111,
101,12,147,42,239,42,22,230,222,29,139,226,88,76,230,108,58,178,88,28,126,48,105,217,222,81,192,174,61,124,45,44,
66,209,171,27,157,174,85,158,227,242,154,142,174,6,171,131,123,109,177,244,167,169,245,30,162,155,165,28,195,77,22,151,
211,208,204,126,83,163,115,79,208,64,93,92,183,63,134,110,233,181,251,231,71,208,40,111,193,156,210,134,141,72,83,147,
227,180,151,225,146,93,134,111,133,156,123,241,12,63,230,191,237,44,126,78,208,229,62,206,227,119,207,46,107,232,41,253,
255,0,206,71,194,206,63,248,142,31,232,127,218,79,147,180,57,79,179,184,124,242,230,190,130,159,223,252,227,225,107,30,
252,71,15,249,175,251,73,242,118,135,41,246,119,19,231,151,54,244,52,254,255,0,231,31,11,88,247,226,24,127,161,255,
0,105,62,78,208,229,62,206,226,252,243,102,190,130,159,223,252,195,225,107,30,252,71,15,249,175,251,73,242,118,135,41,
246,119,19,231,155,54,244,52,254,255,0,231,31,11,56,255,0,226,56,127,205,127,218,79,147,180,57,79,179,184,124,242,
230,222,134,159,223,252,228,252,45,99,223,136,225,255,0,53,255,0,105,62,78,208,229,62,206,226,252,242,230,190,130,159,
223,252,227,225,111,30,252,67,15,244,63,237,39,201,218,28,167,217,220,62,121,115,95,65,79,239,254,113,240,181,143,126,
33,135,252,215,253,164,249,59,67,148,251,59,135,207,46,107,232,41,253,255,0,206,62,22,113,227,252,195,15,244,63,237,
39,201,218,28,167,217,220,62,121,115,95,65,79,239,254,98,15,75,56,241,254,97,65,232,127,218,79,147,180,57,79,179,
184,124,243,102,190,130,159,223,252,196,124,43,227,191,136,208,122,31,246,147,228,237,14,83,236,238,31,60,217,183,161,167,
247,255,0,49,63,11,56,240,31,192,112,255,0,154,255,0,180,159,39,104,114,159,103,113,62,121,179,111,65,79,239,254,
113,240,181,143,254,35,135,252,215,253,164,249,59,67,148,251,59,135,207,46,107,232,41,253,255,0,206,62,22,177,227,252,
199,15,249,175,251,73,242,118,135,41,246,119,23,231,155,53,244,20,254,255,0,231,31,11,88,239,226,24,127,161,255,0,
105,62,78,208,229,62,206,225,243,205,154,250,10,127,127,243,19,240,179,142,91,248,5,7,161,255,0,105,79,147,148,57,
79,179,184,203,231,159,53,244,20,254,255,0,230,33,189,43,227,92,77,13,15,161,255,0,105,62,78,208,229,62,206,227,
37,191,62,104,246,208,167,247,255,0,49,115,210,222,57,107,10,10,15,67,254,210,159,39,104,114,159,103,113,30,252,217,
159,5,10,127,127,243,20,61,44,99,132,220,208,80,159,159,246,149,249,59,67,148,251,59,136,183,231,205,62,207,79,239,
254,98,126,22,113,190,88,125,7,249,254,210,159,39,40,114,159,103,113,94,252,249,167,6,30,159,223,252,196,124,44,227,
223,136,97,255,0,53,255,0,105,101,242,114,135,41,246,119,24,252,243,102,190,130,159,223,252,196,252,45,99,223,136,97,
254,135,253,165,62,78,208,229,62,206,226,124,243,102,190,130,159,223,252,195,225,107,29,252,67,15,249,175,251,73,242,118,
135,41,246,119,15,158,108,215,208,83,251,255,0,152,124,45,99,223,136,97,255,0,53,255,0,105,62,78,208,229,62,206,
226,252,243,102,190,130,159,223,252,195,225,103,30,252,71,15,249,175,251,73,242,118,135,41,246,119,15,158,92,215,208,83,
251,255,0,152,143,133,156,123,241,28,63,230,191,237,43,242,118,135,41,246,119,19,231,155,53,244,20,254,255,0,231,31,
11,56,255,0,226,56,127,205,127,218,79,147,180,57,79,179,184,159,60,185,175,160,167,247,255,0,56,248,90,199,191,16,
195,254,107,254,210,124,157,161,202,125,157,197,249,230,205,125,5,63,191,249,199,194,214,63,248,142,31,243,95,246,147,228,
237,14,83,236,238,39,207,46,107,232,41,253,255,0,206,62,22,177,239,196,48,255,0,154,255,0,180,159,39,104,114,159,
103,112,249,229,205,189,5,63,191,249,199,194,214,61,111,224,56,127,161,255,0,105,62,78,208,229,62,206,226,252,243,102,
190,130,159,223,252,228,124,44,99,199,249,141,7,161,255,0,105,62,78,208,229,62,206,225,243,205,155,122,10,127,127,243,
19,240,177,142,143,230,52,30,135,253,164,249,59,67,148,251,59,135,207,54,107,232,41,253,255,0,204,62,22,177,239,196,
48,255,0,154,255,0,180,159,39,104,114,159,103,112,249,230,205,125,5,63,191,249,137,248,90,199,127,16,195,253,15,251,
74,124,157,161,202,125,157,195,231,155,53,244,20,254,255,0,230,35,225,107,30,252,67,15,244,63,237,43,242,118,135,41,
246,119,15,158,108,215,208,83,251,255,0,152,159,133,172,119,241,10,15,67,254,210,159,39,40,114,159,103,112,249,230,205,
125,5,63,191,249,137,29,45,99,191,136,80,122,31,246,147,228,237,14,83,236,238,47,207,54,105,232,41,253,255,0,204,
88,116,181,141,30,56,125,0,243,63,237,40,247,59,71,148,251,59,140,227,191,46,103,195,66,159,223,252,196,142,150,49,
123,239,65,67,254,127,180,167,201,218,60,167,217,220,108,91,242,102,62,134,31,127,243,22,248,88,197,45,252,95,69,254,
127,106,199,228,237,46,83,236,54,124,242,99,189,4,58,229,222,62,21,177,79,196,40,255,0,207,237,79,147,180,185,79,
179,184,124,242,99,253,12,62,247,230,35,225,95,21,229,67,71,254,127,106,124,157,165,202,125,157,193,239,201,143,244,48,
251,223,152,14,149,177,83,198,134,139,252,254,212,249,61,75,148,251,59,130,223,143,48,244,48,251,255,0,152,200,58,86,
196,255,0,16,162,255,0,63,181,79,147,212,185,79,179,184,205,111,197,142,127,228,195,174,93,229,135,74,184,143,60,62,
143,210,255,0,106,159,39,169,242,159,97,154,223,131,27,232,97,215,46,242,195,165,90,241,253,31,73,233,127,181,99,242,
126,159,41,246,27,22,251,248,190,26,49,235,151,121,111,133,74,210,119,195,169,62,115,253,169,242,126,28,167,216,100,183,
223,197,122,24,245,203,188,187,122,83,170,231,134,81,252,231,251,86,63,39,225,202,125,134,107,125,204,75,255,0,42,61,
114,239,44,122,83,170,34,222,246,82,121,156,255,0,106,158,64,143,41,246,25,45,246,177,11,252,168,245,203,188,129,210,
125,85,255,0,139,233,71,233,63,218,158,64,135,41,246,25,173,246,241,28,52,163,215,46,241,240,155,84,71,240,42,95,
75,189,169,228,8,242,159,97,154,223,102,191,162,143,92,187,195,122,74,168,190,244,116,222,151,123,84,121,12,121,79,176,
206,59,236,87,123,105,71,174,93,230,95,132,153,180,255,0,3,166,249,206,246,172,124,133,30,83,236,54,61,245,42,240,
83,143,91,239,49,187,164,138,130,210,60,14,152,95,157,220,127,106,190,65,143,41,246,24,61,245,171,250,56,245,190,243,
131,139,102,218,204,69,134,57,38,34,51,252,155,60,86,250,23,63,13,150,66,139,186,90,207,35,157,238,227,21,152,197,
194,115,243,120,150,165,213,222,121,153,234,12,174,221,118,208,134,137,224,49,56,167,85,152,175,178,204,226,92,95,125,149,
33,4,160,37,0,190,251,168,82,192,157,143,20,50,76,144,235,30,106,88,205,74,206,231,103,10,199,42,40,101,107,155,
43,216,91,193,205,54,33,112,49,56,56,213,90,209,234,242,93,209,214,192,205,56,201,166,182,52,122,248,58,65,158,40,
193,124,112,76,123,92,11,79,208,87,77,60,146,45,234,186,62,151,67,124,234,241,133,164,163,39,212,251,13,166,116,144,
251,120,212,52,223,57,222,213,173,228,124,82,125,135,34,59,231,77,237,166,186,217,39,164,131,249,58,148,254,155,253,168,
178,69,202,125,130,91,231,84,91,32,186,217,83,210,83,199,12,58,151,231,191,218,170,200,215,41,246,26,222,250,21,23,
212,93,108,196,122,76,148,29,176,218,95,158,255,0,106,203,200,75,148,251,13,79,125,74,220,20,227,214,201,61,40,78,
5,134,27,72,63,77,254,213,86,67,30,83,236,53,189,245,43,250,56,245,179,9,233,66,170,251,97,212,159,57,254,213,
151,144,99,202,125,134,183,190,198,33,127,149,30,185,119,148,61,39,214,126,33,74,63,73,222,213,124,129,14,83,236,39,
206,222,37,127,147,30,185,119,152,221,210,117,127,42,42,81,231,119,181,100,178,10,124,167,216,107,150,251,184,190,10,48,
235,151,121,95,132,252,75,241,58,79,243,123,85,249,63,79,148,251,12,62,119,113,190,134,31,123,188,171,186,79,197,47,
113,71,71,231,215,237,85,110,126,151,41,246,119,26,229,190,246,63,130,140,62,247,230,3,165,60,84,15,224,84,95,230,
246,171,242,126,151,41,246,119,24,124,239,99,184,104,195,174,95,152,175,194,166,40,15,240,26,47,243,251,85,249,61,75,
148,251,8,247,225,199,250,24,117,203,188,147,210,174,41,248,133,23,249,253,169,242,122,151,41,246,119,24,189,248,113,254,
134,31,123,243,21,248,87,198,1,218,134,134,223,167,246,149,249,59,71,148,251,59,141,111,126,44,199,208,83,251,255,0,
152,169,233,99,25,252,70,135,252,254,213,126,78,209,229,62,206,227,31,158,76,197,127,145,79,239,254,98,191,11,24,207,
42,10,15,243,253,165,126,78,209,229,62,206,227,23,191,46,101,193,66,159,223,252,197,126,22,49,179,177,195,232,61,15,
251,74,252,157,161,202,125,157,198,63,60,185,167,160,167,247,255,0,49,97,210,198,50,63,152,80,250,31,246,148,249,59,
71,148,251,59,140,190,121,115,47,65,79,239,254,96,122,90,198,239,182,31,67,254,127,180,170,220,237,30,83,236,238,49,
123,242,230,124,20,41,245,207,243,21,29,44,99,87,254,47,161,244,63,237,39,201,218,28,167,217,220,22,252,217,159,13,
10,127,127,243,19,240,177,141,129,181,13,15,161,255,0,105,62,78,209,229,62,206,224,247,229,204,253,5,63,191,249,136,
248,88,199,63,17,161,244,63,237,43,242,118,135,41,246,119,24,252,242,230,158,130,159,223,252,196,124,45,99,223,136,97,
254,135,253,164,249,59,67,148,251,59,140,126,121,115,95,65,79,239,254,97,240,179,143,126,33,135,250,31,246,147,228,237,
14,83,236,238,31,60,217,175,160,167,247,255,0,49,63,11,56,239,226,20,30,135,253,164,249,59,67,148,251,59,139,243,
205,154,122,10,127,127,243,15,133,172,119,241,10,15,67,254,210,124,157,161,202,125,157,195,231,151,52,244,20,254,255,0,
230,31,11,88,231,226,20,30,135,253,164,249,59,67,148,251,59,135,207,46,105,232,41,253,255,0,204,79,194,214,59,248,
133,7,161,255,0,105,62,78,208,229,62,206,225,243,203,154,122,10,127,127,243,17,240,179,142,147,252,2,131,208,255,0,
180,159,39,104,114,159,103,112,249,229,205,125,5,63,191,249,136,248,89,199,121,80,80,15,51,254,210,124,157,161,202,125,
157,196,123,242,230,188,20,41,253,255,0,204,62,22,113,225,252,199,15,244,63,237,43,242,118,135,41,246,119,19,231,151,
53,244,20,254,255,0,230,31,11,88,239,226,24,127,161,255,0,105,79,147,180,57,79,179,184,124,242,230,190,130,159,223,
252,195,225,107,30,252,71,15,244,63,237,43,242,118,135,41,246,119,15,158,92,215,208,83,251,255,0,156,124,45,99,223,
136,97,254,135,253,165,62,78,208,229,62,206,225,243,203,154,250,10,127,127,243,145,240,181,143,126,33,135,250,31,246,149,
249,59,67,148,251,59,135,207,54,107,232,41,253,255,0,206,79,194,214,61,248,134,31,232,127,218,79,147,180,57,79,179,
184,124,242,230,190,130,159,223,252,227,225,111,30,252,67,15,249,175,251,73,242,118,135,41,246,119,15,158,92,215,208,83,
251,255,0,156,124,45,227,223,136,97,255,0,53,255,0,105,62,78,208,229,62,206,225,243,203,154,250,10,127,127,243,143,
133,188,123,241,12,63,230,191,237,39,201,218,28,167,217,220,79,158,92,215,208,83,251,255,0,156,143,133,188,123,241,12,
63,208,255,0,180,159,39,104,114,159,103,113,126,121,115,95,65,79,239,254,114,126,22,241,239,196,48,255,0,154,255,0,
180,159,39,104,114,159,103,112,249,229,205,125,5,63,191,249,199,194,222,61,248,134,31,232,127,218,79,147,180,57,79,179,
184,124,242,230,190,130,159,223,252,228,124,45,99,223,136,97,255,0,53,255,0,105,62,78,208,229,62,206,225,243,205,154,
250,10,127,127,243,143,133,172,123,241,28,63,230,191,237,39,201,218,28,167,217,220,62,121,179,95,65,79,239,254,113,240,
181,143,126,35,135,252,215,253,164,249,59,67,148,251,59,137,243,203,155,122,10,127,127,243,143,133,156,120,255,0,49,195,
254,107,254,210,124,157,161,202,125,157,195,231,151,53,244,20,254,255,0,231,31,11,88,247,226,56,127,205,127,218,79,147,
180,57,79,179,184,124,242,230,222,130,159,223,252,227,225,107,30,252,71,15,249,175,251,73,242,118,135,41,246,119,15,158,
92,219,208,211,251,255,0,156,124,45,99,223,136,225,255,0,53,255,0,105,62,78,208,229,62,206,226,252,243,102,190,130,
159,223,252,228,252,45,99,223,136,97,254,135,253,164,249,59,67,148,251,59,135,207,54,107,232,41,253,255,0,206,71,194,
214,61,202,131,15,31,162,255,0,180,159,39,104,114,159,103,113,30,252,217,175,160,167,247,255,0,57,31,11,56,247,226,
56,127,205,127,218,79,147,180,57,79,179,184,124,243,102,222,134,159,223,252,227,225,103,30,63,204,112,255,0,154,255,0,
180,159,39,104,114,159,103,112,249,230,205,189,13,63,191,249,199,194,198,61,248,142,31,232,127,218,79,147,180,57,79,179,
184,191,60,217,183,160,167,247,255,0,57,63,11,24,232,254,99,65,232,127,218,83,228,237,14,83,236,238,47,207,54,107,
232,41,253,255,0,204,62,22,49,219,223,192,48,255,0,67,254,210,191,39,168,114,159,103,112,249,230,205,189,5,63,191,
249,206,118,39,210,30,100,196,226,116,66,162,58,56,221,177,20,205,210,79,233,18,74,228,80,201,48,180,157,218,210,124,
253,219,14,147,53,223,63,60,204,32,233,198,106,148,95,33,89,251,77,183,212,209,229,75,139,156,92,226,73,38,228,147,
123,149,219,37,109,71,207,165,55,38,229,39,118,203,3,101,76,110,90,251,40,2,164,30,101,0,182,234,128,2,1,98,
84,3,204,133,39,134,232,44,74,2,165,100,98,193,224,160,33,1,60,184,42,82,20,8,30,228,23,40,118,41,97,113,
201,5,202,170,66,57,108,128,113,64,16,129,10,55,80,5,64,242,33,2,0,128,32,28,144,161,66,16,168,8,7,122,
2,74,1,178,1,107,160,3,138,1,116,40,66,4,4,32,38,234,2,21,1,1,40,80,128,33,2,20,4,32,66,132,
4,161,72,242,33,7,149,0,223,138,2,80,11,242,64,57,40,80,150,23,9,98,220,32,184,80,92,32,185,55,221,11,
113,114,133,185,58,146,197,210,36,59,101,44,101,166,78,178,150,26,108,107,54,75,23,194,50,117,149,44,95,8,198,183,
4,209,30,21,146,37,61,169,162,100,171,48,100,60,147,68,58,204,141,100,165,140,92,219,1,2,214,92,29,148,54,4,
1,0,64,66,2,202,21,16,123,144,172,128,226,57,171,99,29,38,88,74,225,205,71,19,100,107,52,91,175,119,106,154,
6,107,16,199,92,238,213,52,75,227,12,25,141,248,171,160,98,235,178,189,105,237,87,68,193,214,100,117,137,162,79,10,
200,214,111,197,91,24,248,70,53,158,212,176,240,132,23,37,140,92,200,212,173,137,166,70,163,125,149,177,142,153,5,219,
165,140,92,136,185,10,146,228,92,246,161,46,46,132,185,28,144,4,4,160,8,66,16,4,32,84,4,1,0,64,57,160,
35,146,164,37,0,186,0,128,40,81,195,138,164,28,144,17,126,196,3,123,32,23,40,5,208,129,10,16,16,132,37,1,
8,2,2,108,128,32,33,1,40,8,64,16,4,4,160,8,8,64,74,0,133,8,9,28,20,0,20,23,36,42,11,128,
161,73,182,202,20,157,236,132,27,160,8,82,80,182,39,154,20,32,177,61,187,161,8,35,185,1,7,130,168,140,139,111,
218,169,8,242,168,66,124,234,148,142,104,8,42,16,173,144,132,89,80,45,189,208,17,220,16,17,201,0,64,16,0,128,
91,185,0,64,57,32,8,7,157,0,64,16,4,1,0,228,133,33,8,74,2,16,4,4,160,8,2,1,201,10,44,132,
28,208,4,1,10,16,18,44,128,132,2,200,9,22,64,16,14,106,20,32,30,84,2,200,44,16,14,72,2,0,151,1,
0,80,182,8,44,16,88,33,73,64,44,133,176,182,252,80,88,148,22,28,16,161,5,137,66,216,132,32,64,72,23,80,
201,34,192,89,67,98,69,174,161,144,243,160,8,5,208,4,2,234,20,114,64,65,11,35,6,138,240,67,18,119,66,142,
72,5,141,208,17,205,8,16,150,28,213,22,22,217,5,136,178,92,150,22,75,146,196,42,5,138,24,216,139,20,22,22,
65,97,100,22,22,65,97,100,37,130,0,128,132,32,64,16,88,43,114,88,37,192,230,168,22,66,4,40,64,20,1,80,
57,168,5,130,160,32,22,221,9,96,128,91,110,40,8,182,200,5,144,11,20,2,200,65,205,0,178,22,192,33,2,0,
128,132,4,160,8,82,16,129,1,40,7,4,1,0,66,147,201,75,129,110,229,72,45,186,0,6,232,82,193,168,11,218,
202,50,146,78,202,2,60,168,82,108,9,66,164,88,13,144,201,32,130,195,159,5,5,139,0,235,112,82,232,205,83,147,
224,32,119,111,228,86,228,112,226,7,109,213,48,101,79,4,35,33,83,17,230,80,163,234,84,132,122,80,18,69,208,21,
177,84,150,34,219,168,65,167,116,184,34,221,168,8,178,160,30,244,2,219,112,64,45,98,128,121,74,2,57,160,28,144,
17,100,2,200,2,2,69,185,160,33,0,229,193,0,178,2,121,217,0,183,50,160,22,236,64,60,202,129,100,3,123,165,
128,178,0,128,90,232,5,144,164,217,0,183,98,1,107,160,22,65,97,96,128,89,10,77,144,17,101,1,60,16,17,100,
2,200,80,128,155,40,44,44,47,218,133,8,5,144,17,107,160,38,200,91,13,37,5,133,144,88,144,59,16,182,38,202,
92,182,22,66,216,16,151,22,26,82,229,176,210,151,26,35,74,92,186,36,233,82,229,209,26,82,227,64,157,41,114,232,
19,110,229,46,100,162,77,148,45,136,178,183,22,22,55,65,97,98,151,22,22,65,98,109,186,133,176,178,18,192,4,45,
133,174,130,195,73,191,5,110,77,17,165,46,93,1,165,46,52,6,146,151,26,3,74,92,154,4,105,75,147,68,89,46,
77,17,167,116,184,209,35,74,183,26,32,132,38,137,22,66,104,141,41,114,104,145,165,91,146,194,219,165,197,133,146,228,
176,178,92,88,139,42,75,11,32,177,22,221,9,96,65,28,144,150,22,238,66,11,32,34,214,64,44,132,22,64,44,132,
10,129,100,2,200,9,178,0,70,232,5,172,80,17,197,80,66,16,155,32,33,0,242,168,6,234,144,91,189,0,80,5,
64,40,8,243,160,39,130,2,16,4,1,1,63,74,1,228,80,19,193,80,66,1,100,2,214,40,7,20,4,168,5,183,
84,164,217,8,72,29,168,82,192,118,168,2,20,40,91,22,3,109,144,202,40,182,155,121,84,185,158,141,137,0,184,128,
18,246,44,96,219,212,8,3,137,82,247,51,240,106,63,73,129,114,9,105,2,220,108,163,231,51,138,109,94,37,110,59,
202,166,166,192,54,62,85,108,96,155,69,181,93,75,25,105,95,105,82,59,21,185,140,146,224,34,197,83,27,11,14,205,
144,52,65,176,67,17,186,16,128,168,2,232,65,107,251,80,2,59,80,132,16,128,139,118,42,8,181,208,4,2,221,200,
8,33,0,242,160,34,200,7,165,1,22,230,128,144,128,158,104,8,217,64,56,149,64,64,16,19,203,100,0,247,160,34,
200,9,0,32,22,64,56,27,32,34,196,160,45,109,208,3,126,196,3,128,80,164,218,193,80,45,222,161,65,27,113,64,
66,1,186,1,205,1,33,66,132,22,32,241,65,97,207,116,40,230,128,148,1,11,96,130,194,200,91,18,60,170,22,196,
233,75,150,194,219,112,80,182,22,223,130,22,196,216,165,203,162,45,222,133,209,38,221,202,92,186,35,74,92,186,36,217,
46,93,16,27,178,151,46,137,54,75,151,68,157,61,202,92,186,35,74,92,170,4,232,75,153,120,50,116,169,113,160,70,
146,173,198,128,210,151,26,3,73,75,141,6,52,169,114,232,19,164,165,198,128,210,82,227,64,105,217,46,93,1,164,165,
198,131,36,48,240,75,151,193,141,5,75,151,64,157,29,201,114,248,49,164,165,198,128,208,123,18,228,240,100,104,75,147,
64,104,238,86,227,64,104,75,147,64,141,41,113,224,193,111,114,92,197,192,169,106,183,49,208,26,85,185,52,8,45,183,
36,185,28,74,216,223,130,183,49,104,89,83,22,136,182,232,75,11,33,44,44,132,176,176,178,18,196,89,82,17,100,37,
129,178,11,11,42,75,4,33,22,228,130,196,122,80,150,22,221,8,77,144,17,201,82,19,201,0,178,0,128,32,22,230,
132,34,198,234,130,119,64,69,130,16,130,16,11,109,196,160,38,222,148,4,115,217,0,64,66,1,100,1,0,242,160,27,
246,32,29,214,64,60,136,9,243,32,38,200,81,109,236,132,32,221,1,54,64,45,186,2,64,80,13,144,34,80,160,32,
72,148,185,146,38,219,168,91,0,9,217,10,163,119,168,204,26,3,123,79,119,37,131,103,42,52,210,90,181,144,79,144,
161,140,157,138,146,110,173,140,28,155,42,123,46,169,131,43,115,116,37,201,217,1,42,145,11,216,32,185,97,227,118,40,
245,27,35,29,45,133,180,129,198,254,133,46,108,84,237,183,97,5,135,77,193,212,62,164,82,36,169,89,105,71,90,40,
91,176,219,138,202,230,153,71,132,91,110,212,49,104,29,172,132,177,22,84,150,35,130,16,30,8,66,57,32,7,138,160,
141,148,3,138,1,202,246,84,3,195,177,1,84,4,27,32,7,200,160,30,69,64,27,132,4,243,224,128,142,40,0,64,
74,2,59,208,18,128,20,3,107,160,36,122,16,13,144,17,100,4,132,2,219,32,39,146,0,133,39,146,20,114,80,16,
128,32,10,2,55,66,139,238,133,30,116,1,0,228,133,1,1,54,66,216,91,145,65,98,71,27,33,82,36,14,229,46,
102,145,107,40,84,133,182,224,20,185,146,136,177,75,151,68,157,59,37,203,162,72,111,114,151,50,81,36,48,246,41,115,
53,2,218,18,230,74,153,33,157,202,92,201,83,100,245,123,169,115,37,72,145,25,83,72,201,82,44,34,36,240,83,72,
205,81,100,136,79,98,105,25,42,12,183,82,123,20,210,51,84,25,61,73,236,83,72,201,80,101,186,130,121,41,166,101,
226,236,142,160,246,38,152,88,118,88,83,146,62,42,154,102,75,10,223,1,62,12,123,19,194,23,197,31,17,30,14,123,
19,76,120,171,39,193,93,110,9,225,12,150,13,241,18,41,93,216,158,16,120,156,184,128,165,119,98,158,17,21,96,229,
196,79,130,187,177,60,34,47,137,177,224,206,225,100,240,136,190,41,46,34,124,24,252,149,60,33,124,81,241,17,224,231,
228,171,166,79,21,124,68,120,57,236,77,50,120,179,226,35,168,35,240,85,211,48,241,103,196,71,80,123,19,76,158,44,
199,82,109,241,85,211,49,241,119,196,71,82,123,19,72,120,6,71,84,108,154,68,240,12,169,139,187,117,116,141,110,137,
83,25,236,89,41,26,221,38,84,199,220,174,145,139,164,200,49,149,116,140,29,34,189,89,236,87,72,193,210,100,22,110,
174,145,139,166,87,70,201,115,13,6,52,171,115,29,6,84,139,43,114,56,145,110,228,185,134,136,178,164,113,34,200,99,
98,45,117,110,75,19,100,185,26,33,9,98,21,33,5,8,194,16,33,2,1,207,116,32,228,133,22,84,129,0,242,33,
2,1,230,84,50,57,33,2,2,121,40,1,84,21,218,200,2,0,128,32,34,232,2,2,108,128,142,72,9,230,128,158,
72,8,186,2,111,116,3,157,144,4,0,91,100,4,161,73,80,164,142,8,0,10,20,176,22,191,4,51,72,150,180,147,
168,131,107,218,234,55,192,103,8,95,206,107,81,97,183,0,46,161,178,233,108,64,220,143,24,219,185,53,112,9,105,63,
164,202,146,56,4,53,187,112,17,196,113,186,166,37,80,132,142,60,16,182,38,214,216,160,176,224,108,169,26,177,6,246,
224,132,100,130,80,169,216,92,246,159,74,150,50,210,124,101,129,35,129,70,84,218,216,88,11,155,21,12,210,79,83,42,
225,99,193,84,107,148,108,65,27,42,98,209,84,48,34,202,145,160,132,176,242,33,10,170,2,2,16,4,3,101,1,5,
80,66,1,116,4,114,64,79,36,3,189,0,186,1,110,196,3,154,2,121,168,2,160,29,130,1,220,128,4,4,242,64,
46,128,118,32,37,0,230,119,64,20,40,228,133,5,1,8,8,60,80,19,117,10,69,247,64,89,172,123,156,26,26,73,
113,176,28,207,147,181,5,207,103,151,186,34,233,71,54,53,178,101,190,143,115,54,39,19,175,105,169,176,217,93,30,219,
31,28,183,79,210,133,61,172,62,228,239,116,36,212,205,152,116,93,139,177,174,224,37,150,8,221,243,93,32,35,208,141,
165,180,169,73,236,70,65,238,70,247,67,187,113,209,158,33,255,0,139,165,255,0,213,83,73,113,134,166,184,8,119,185,
35,221,12,193,227,116,105,94,63,239,148,191,250,169,117,198,85,25,189,136,213,147,220,183,211,180,31,190,244,125,86,223,
45,109,47,254,170,154,113,227,54,198,133,103,178,12,194,125,204,221,55,127,252,135,84,63,239,148,191,250,170,120,72,113,
153,120,181,126,67,48,201,238,112,233,154,29,228,201,21,3,254,249,75,255,0,170,163,171,14,51,56,224,177,47,101,54,
106,191,160,78,150,162,62,62,78,156,127,222,169,255,0,245,22,46,181,62,81,200,142,91,141,123,41,51,25,232,55,165,
64,55,202,51,255,0,226,169,255,0,245,22,62,30,159,40,216,178,172,115,217,69,152,36,232,111,164,168,143,223,50,180,
194,223,245,48,127,234,40,241,20,185,70,248,100,185,140,182,80,125,157,230,19,209,79,72,45,248,217,106,97,254,60,63,
109,98,241,52,185,71,34,59,159,205,31,250,119,217,222,87,224,191,62,13,190,230,167,245,209,125,181,135,141,81,229,123,
205,235,115,121,167,217,223,92,123,204,110,232,231,58,51,103,229,233,193,254,246,47,182,167,141,209,229,251,205,209,220,198,
108,255,0,211,75,174,61,229,126,224,115,107,118,118,3,56,255,0,18,63,180,177,241,186,92,175,121,190,59,149,205,190,
203,46,184,247,147,247,11,154,71,28,18,97,254,36,127,105,96,241,148,121,94,243,147,13,200,230,207,253,52,186,227,222,
88,100,156,201,109,240,137,71,248,145,253,165,131,198,210,229,123,251,142,76,55,27,154,191,244,239,174,63,152,145,146,243,
0,54,56,91,253,100,127,105,96,241,212,185,94,254,227,124,119,23,154,191,244,239,174,63,152,200,204,147,152,28,71,252,
49,254,178,63,180,176,121,141,21,245,189,253,199,34,27,134,205,158,191,23,125,113,252,198,211,50,30,62,119,247,184,143,
241,99,251,75,91,204,169,114,189,231,42,59,134,204,189,3,235,93,230,102,244,127,152,29,195,14,62,182,63,180,177,242,
149,46,81,159,200,156,199,134,139,236,239,54,25,209,174,102,112,191,189,166,223,222,51,237,40,243,42,124,102,75,113,120,
213,182,30,226,227,163,92,196,77,134,28,226,127,188,103,181,99,229,40,113,155,190,69,226,185,6,120,186,44,205,50,58,
205,194,222,124,143,103,181,71,153,67,128,45,199,215,95,73,88,233,65,208,174,116,159,120,240,105,13,255,0,180,223,106,
195,202,75,129,51,103,201,104,199,233,84,138,245,155,204,232,23,63,184,2,50,252,230,253,142,111,181,71,143,124,150,22,
231,240,203,109,120,117,190,227,97,158,231,254,144,159,195,45,213,31,38,147,251,84,241,233,240,69,155,22,71,130,95,75,
17,14,183,220,108,55,220,233,210,59,197,219,149,107,136,238,96,246,171,227,117,94,200,62,162,188,159,44,91,113,80,235,
253,12,237,247,54,244,150,71,255,0,74,87,124,209,237,81,226,107,114,24,89,102,82,182,226,225,214,251,140,173,247,53,
116,152,238,25,78,187,230,183,218,167,140,87,244,108,207,201,249,58,219,140,135,111,113,39,220,209,210,104,216,229,42,255,
0,51,71,181,95,24,175,232,216,88,12,153,255,0,172,135,111,112,255,0,246,105,233,48,127,252,41,95,243,71,181,60,
98,191,163,101,242,126,77,246,200,118,247,3,238,105,233,51,255,0,229,74,239,152,61,170,120,197,127,70,203,228,236,153,
255,0,172,135,111,113,67,238,108,233,48,113,202,181,195,244,7,181,60,106,183,163,102,62,76,202,62,217,79,183,184,161,
247,55,244,146,14,249,90,183,230,143,106,120,221,110,67,30,75,202,126,215,14,222,226,142,247,56,116,147,199,238,98,176,
121,64,246,171,227,149,86,216,51,7,148,101,111,102,46,29,189,198,188,158,231,142,144,227,248,217,118,164,121,135,181,79,
31,159,33,147,200,88,9,125,28,84,59,123,141,57,122,6,207,177,19,171,0,168,30,97,237,87,202,13,125,86,22,230,
240,175,102,34,15,215,250,26,146,244,39,157,99,105,47,193,102,0,118,219,218,175,148,184,211,31,37,105,75,232,214,143,
89,168,238,136,243,99,111,255,0,9,151,232,85,102,113,226,101,123,142,147,217,56,245,156,233,122,53,204,49,60,181,244,
36,17,203,80,246,171,229,74,102,47,112,184,169,107,141,159,172,215,127,71,184,243,79,240,47,243,183,218,178,242,181,46,
22,106,150,224,177,247,213,14,212,98,118,64,199,64,254,6,15,248,141,246,170,179,122,60,102,185,111,127,152,240,83,237,
70,39,100,44,122,223,192,71,172,111,181,101,229,106,28,163,76,183,191,204,248,41,118,174,242,159,112,88,255,0,228,243,
235,27,237,89,121,90,135,43,222,106,123,223,230,158,139,181,119,148,118,67,204,3,250,57,222,177,158,213,86,109,67,149,
239,48,123,223,230,214,213,67,182,61,229,14,66,204,68,237,134,187,214,51,218,178,89,182,31,149,239,52,203,123,252,223,
208,62,184,247,148,126,65,204,160,95,222,183,159,36,140,251,75,37,155,97,185,126,243,68,183,191,206,120,48,239,174,61,
230,7,228,124,200,56,97,50,252,246,125,165,154,205,112,220,191,127,113,170,91,223,231,156,24,87,215,31,204,80,228,124,
204,120,96,211,31,35,217,246,150,94,86,194,242,215,111,113,166,91,223,231,223,101,125,113,252,198,55,100,124,210,46,78,
11,63,207,103,218,89,121,91,11,233,23,111,113,165,239,127,159,189,152,73,117,195,243,24,126,226,243,71,228,89,190,123,
62,210,190,86,194,122,69,219,220,107,249,190,221,15,216,229,215,15,204,88,100,140,212,238,24,36,255,0,61,159,105,60,
173,132,244,139,183,184,143,123,237,208,253,146,93,112,252,196,59,36,102,182,113,193,103,31,166,207,180,175,149,176,158,145,
118,247,24,61,239,183,67,246,73,117,195,243,26,147,101,156,195,0,38,76,26,179,110,37,172,213,245,45,209,204,48,210,
217,81,28,12,70,227,243,202,55,115,193,207,212,175,238,185,203,150,25,160,118,153,224,146,39,118,72,210,223,173,114,227,
56,203,232,187,158,122,190,30,173,7,163,90,14,47,157,53,239,49,222,203,35,142,65,34,234,152,145,181,144,129,1,59,
33,9,60,80,17,196,42,64,128,114,64,69,246,84,131,154,0,128,93,8,79,53,0,64,65,42,130,57,112,64,16,1,
193,0,60,16,17,112,128,113,217,1,33,0,230,128,148,4,92,91,100,4,32,36,121,80,18,55,64,56,32,27,168,9,
243,33,73,8,84,74,134,72,145,193,67,36,101,108,100,179,85,188,203,7,45,118,57,84,240,237,198,237,18,120,93,199,
200,7,4,70,82,182,217,50,165,194,219,43,99,91,154,224,40,79,157,100,145,165,187,145,196,243,66,18,55,217,54,21,
38,217,58,54,82,230,199,79,136,112,59,32,104,179,99,46,23,187,71,148,128,177,114,177,178,20,92,149,238,186,203,22,
119,220,118,217,20,132,169,113,59,152,200,33,102,153,199,113,177,82,132,28,149,33,42,20,202,201,8,60,1,242,238,177,
113,55,66,171,143,1,114,90,237,156,5,187,185,41,176,223,117,53,173,106,49,62,50,215,11,218,220,136,224,86,73,220,
227,212,166,226,80,130,13,150,70,134,136,242,33,8,222,234,220,196,132,37,136,178,160,40,10,147,178,164,8,1,59,32,
28,212,3,154,160,175,52,1,1,59,160,28,208,14,92,80,4,4,142,61,232,7,52,3,146,1,112,128,158,245,1,10,
128,160,7,100,4,239,100,2,251,113,84,4,40,7,100,8,29,130,133,8,2,2,57,40,83,179,150,178,166,97,205,248,
219,48,172,187,133,207,95,84,237,203,99,22,108,99,229,61,199,197,99,123,220,64,82,82,81,87,147,177,182,134,30,173,
121,232,82,139,111,152,253,53,147,125,203,57,43,5,193,99,204,29,46,231,168,33,133,166,238,165,160,156,83,192,63,178,
106,94,9,121,238,141,135,184,149,199,241,157,39,163,77,92,237,231,146,75,15,29,60,92,148,121,184,79,163,97,157,46,
244,19,209,84,66,159,162,254,140,32,196,42,216,3,124,60,211,54,13,86,224,124,34,160,62,103,121,67,91,218,182,40,
205,253,38,112,39,83,15,29,84,227,126,147,75,26,247,99,244,165,136,23,55,13,160,192,48,152,137,54,188,114,214,62,
220,174,100,120,23,29,161,171,102,135,57,199,240,143,129,36,121,9,61,210,93,50,205,33,121,205,212,237,191,224,179,9,
165,183,211,25,83,66,60,70,94,30,167,40,196,239,116,127,76,141,248,185,198,47,255,0,181,82,127,233,38,132,120,137,
225,234,114,141,105,125,209,157,50,202,11,95,156,24,65,227,255,0,12,163,255,0,210,87,66,60,68,240,243,91,36,206,
124,253,55,244,159,84,62,253,153,161,113,255,0,252,101,39,254,146,158,10,28,70,197,140,174,182,77,154,47,233,131,164,
128,239,254,161,136,249,112,218,79,253,37,143,129,135,17,154,204,49,62,145,145,240,189,159,228,22,151,29,128,247,140,58,
148,127,248,212,240,20,223,1,146,204,241,81,217,81,154,242,244,151,156,165,23,118,49,21,207,49,67,78,63,252,106,60,
61,62,35,106,206,113,171,252,215,216,105,187,164,60,225,125,241,150,127,224,224,251,10,120,181,46,35,114,207,113,235,252,
215,216,99,127,72,25,169,247,15,197,239,255,0,118,132,127,161,79,20,165,197,239,54,199,116,89,140,118,86,125,157,198,
187,243,182,102,121,223,22,117,187,160,132,127,161,99,226,148,184,189,230,213,186,140,205,108,172,250,151,113,71,102,236,192,
230,144,236,86,67,126,63,123,140,127,161,71,131,165,201,247,155,163,186,204,209,127,158,250,151,113,133,217,147,25,118,238,
196,229,249,145,253,149,131,193,81,228,251,205,235,117,249,170,255,0,61,245,46,226,163,48,98,123,223,16,148,254,139,62,
202,158,37,75,147,239,54,173,216,102,223,104,125,75,184,171,177,220,72,143,227,9,189,12,251,43,31,17,165,201,247,155,
99,187,28,217,127,168,125,75,184,212,155,22,175,123,174,107,166,63,55,236,162,192,209,228,251,204,101,186,236,214,91,113,
18,236,238,53,157,137,86,129,127,13,155,252,191,101,95,17,163,201,49,249,89,154,175,245,15,179,184,198,236,90,184,112,
171,151,252,190,197,60,159,65,253,68,95,150,89,188,118,98,37,217,220,98,56,214,36,15,139,95,55,249,126,202,121,55,
14,254,162,237,42,221,198,118,182,98,95,82,238,44,49,252,85,191,207,230,244,55,216,176,121,94,21,253,69,218,111,142,
239,179,216,236,196,190,168,247,19,247,75,140,105,1,184,132,158,134,251,22,62,72,194,242,61,253,230,229,190,54,126,149,
188,101,245,71,184,199,247,69,140,234,191,190,50,124,214,251,17,229,88,94,71,188,45,240,179,235,223,198,95,84,123,129,
205,24,219,127,164,31,243,25,236,83,201,24,94,71,188,217,243,143,159,47,245,31,118,61,197,126,235,241,214,222,213,228,
249,99,103,177,98,242,108,39,35,181,153,199,124,188,253,127,168,251,177,238,7,57,227,182,254,27,255,0,218,103,177,60,
141,133,228,118,179,47,156,220,253,255,0,159,247,99,220,87,238,207,31,31,207,27,234,155,236,79,35,97,121,61,172,201,
111,153,159,47,243,215,179,30,226,70,119,199,135,243,182,31,240,155,236,88,188,147,11,201,237,102,216,239,159,159,45,181,
151,179,30,226,223,119,56,233,31,194,34,245,77,88,249,19,11,201,237,54,124,232,103,190,149,123,40,12,243,143,3,127,
10,101,191,187,10,121,19,13,201,237,50,91,232,103,124,53,23,178,139,140,249,143,14,53,76,245,97,79,33,225,184,187,
76,150,250,25,215,12,227,236,162,14,123,199,9,254,16,203,246,245,97,79,33,225,184,187,76,254,116,51,171,91,78,62,
202,32,231,188,123,241,166,122,176,178,242,38,27,139,180,195,231,67,58,244,145,246,81,3,61,227,214,183,133,51,213,132,
242,30,27,139,180,139,125,12,239,210,71,217,67,238,231,28,252,98,63,86,19,200,152,110,79,105,126,116,115,191,72,189,
148,71,221,206,57,127,225,17,250,166,169,228,76,55,39,180,191,58,25,219,255,0,49,123,40,159,187,140,108,159,225,17,
250,160,158,69,195,241,118,133,190,118,117,233,23,178,137,25,223,26,35,122,136,253,83,83,200,184,126,79,104,249,205,206,
189,34,246,80,251,181,198,143,243,150,122,166,167,145,176,252,158,210,61,242,243,151,254,106,246,81,3,58,99,95,141,51,
213,181,95,35,97,185,61,166,63,57,121,215,165,94,202,36,103,44,96,241,170,30,173,169,228,108,63,39,180,191,57,89,
207,165,94,202,31,118,24,201,63,194,135,204,111,177,95,35,225,185,61,172,143,124,172,235,210,175,101,17,247,99,141,254,
59,254,70,251,19,200,248,110,79,107,39,206,78,119,233,151,179,30,224,51,118,52,127,159,31,152,223,98,121,35,13,200,
237,99,231,31,58,244,255,0,118,61,192,230,220,111,149,123,135,232,55,216,158,72,195,114,59,88,249,197,206,159,249,255,
0,118,61,197,155,154,241,179,253,32,255,0,152,207,98,121,35,13,200,237,97,111,137,157,122,127,187,30,227,40,205,88,
205,191,135,191,230,51,216,167,146,48,220,142,214,108,249,198,206,189,63,221,143,113,63,117,24,203,184,226,15,249,172,251,
40,178,140,50,250,157,175,188,197,239,135,157,191,245,31,118,61,197,134,99,197,185,226,18,252,214,125,148,242,86,31,145,
218,251,202,183,192,206,190,209,247,99,220,91,238,139,22,225,239,140,191,53,159,101,60,149,135,228,118,190,240,247,192,206,
126,208,253,152,247,18,220,195,138,158,56,140,222,134,125,149,30,85,135,228,123,251,204,150,239,179,159,180,63,102,63,148,
202,49,188,70,192,251,225,55,161,159,101,79,37,225,249,30,254,243,53,187,204,227,237,15,217,143,229,46,49,188,79,150,
37,63,161,159,101,79,38,97,249,29,175,188,191,46,243,143,180,63,102,31,148,179,113,172,69,219,28,74,115,230,103,217,
79,37,225,249,29,175,188,124,188,206,126,208,253,152,126,82,227,21,174,31,207,117,254,124,109,63,85,148,150,87,65,236,
141,189,111,227,115,101,61,223,102,208,126,117,69,46,152,175,133,140,174,197,95,44,93,93,93,45,61,91,8,220,29,175,
230,117,194,210,242,157,23,122,83,105,254,248,172,118,80,223,19,194,199,193,227,240,209,169,30,29,127,9,93,118,156,106,
236,191,150,177,35,118,68,252,50,119,112,45,241,90,79,147,226,159,49,11,108,107,99,112,171,206,243,227,215,250,156,10,
217,118,229,179,215,108,63,246,122,175,131,232,246,63,53,250,154,103,147,198,50,166,39,132,234,148,1,83,78,55,235,98,
27,129,253,166,241,31,82,236,240,185,149,42,250,182,62,39,222,120,140,251,113,57,134,83,122,139,248,148,215,214,143,7,
76,118,174,157,107,156,225,14,11,176,60,113,62,116,32,64,60,136,66,16,132,241,84,15,58,16,142,125,202,129,109,208,
4,3,143,4,32,64,55,64,71,214,128,32,23,64,16,15,42,0,128,32,1,64,59,174,168,8,8,40,9,8,2,1,
186,2,119,186,1,189,248,40,82,121,33,73,10,25,88,184,30,42,151,51,140,117,23,107,116,27,184,111,216,177,110,251,
14,76,41,168,59,205,107,44,94,77,201,43,27,27,93,70,239,114,132,246,221,102,113,155,185,83,116,49,101,74,166,54,
37,46,44,100,107,124,93,93,246,11,6,248,14,77,58,118,90,69,196,110,3,113,167,202,177,210,92,6,255,0,3,43,
121,218,137,44,104,191,62,245,46,203,224,162,185,193,118,251,52,122,18,197,115,124,8,160,125,150,118,56,209,149,140,128,
71,38,206,37,135,183,143,208,177,109,173,134,232,198,157,77,82,213,206,99,124,47,96,221,187,114,112,59,21,148,102,153,
162,173,9,193,93,173,92,124,6,43,88,172,206,59,68,161,7,149,10,100,109,175,196,130,177,102,250,108,200,30,45,164,
180,111,196,44,45,196,111,211,91,26,212,99,146,61,34,252,65,224,86,106,87,52,213,163,163,175,131,128,194,120,172,206,
35,28,208,150,35,126,1,83,22,84,148,32,228,169,72,218,200,64,132,8,8,64,55,80,16,168,8,9,64,16,14,72,
7,153,0,64,45,222,128,11,32,39,154,1,230,64,16,4,3,154,0,160,10,130,111,178,20,32,35,146,133,8,2,3,
181,129,224,47,196,164,19,212,151,69,72,14,238,27,57,253,161,183,250,206,193,112,241,56,184,210,243,86,185,30,147,36,
220,237,92,195,248,181,30,141,37,195,199,209,241,123,17,246,76,191,155,235,50,222,2,112,220,183,73,75,67,74,231,7,
9,76,122,175,181,181,6,159,223,29,253,183,237,216,10,213,75,13,58,158,125,119,234,253,236,59,92,126,127,134,192,69,
225,50,152,43,45,178,219,213,199,210,245,28,252,75,22,172,197,235,252,59,19,174,169,172,169,224,39,169,144,200,224,59,
5,246,104,238,104,3,185,118,17,138,138,180,85,145,226,171,87,169,94,126,18,172,155,124,108,212,51,11,113,226,169,174,
230,55,203,116,23,49,153,187,208,92,194,249,205,248,160,185,78,183,125,202,16,117,224,33,110,65,156,30,104,46,80,203,
99,197,9,114,4,229,1,6,77,67,138,20,198,95,99,185,66,220,175,93,222,161,83,42,102,66,233,21,235,199,106,150,
46,145,6,126,195,100,177,116,202,26,131,218,150,50,85,12,110,169,237,41,162,95,8,99,53,29,225,44,60,33,67,40,
35,138,88,154,102,35,40,3,143,210,150,26,102,55,77,202,225,44,52,138,117,189,165,44,20,129,152,91,136,82,197,210,
49,153,110,14,225,44,93,51,19,164,29,168,52,138,235,239,8,91,130,254,255,0,165,75,25,105,21,46,239,10,216,105,
16,93,183,16,150,46,147,35,95,122,150,26,99,95,122,88,105,178,53,247,132,177,116,216,215,222,150,14,108,106,29,161,
44,77,33,171,188,37,139,164,53,247,165,134,155,26,251,210,195,73,141,125,233,97,166,203,7,247,132,177,116,201,215,191,
16,165,134,155,29,103,120,75,23,77,150,235,59,194,88,105,178,122,206,87,9,98,233,178,122,205,184,133,44,93,54,72,
146,251,93,44,60,35,44,36,229,112,150,47,132,101,219,47,127,210,150,30,17,153,4,160,126,18,150,47,133,101,196,221,
133,52,75,225,89,113,45,248,148,209,47,133,101,132,182,230,154,37,240,204,184,169,35,240,148,209,42,174,203,138,142,245,
52,12,188,97,153,27,81,183,20,209,42,174,204,130,174,195,138,104,15,24,101,197,93,185,166,129,30,33,150,240,178,90,
70,171,3,196,29,238,174,137,173,215,185,150,10,215,193,102,182,65,160,127,38,227,226,249,143,22,249,182,238,92,44,70,
2,21,117,173,79,143,188,244,185,70,235,241,121,125,161,55,167,77,112,55,179,161,237,94,238,99,153,138,224,84,88,155,
31,83,134,134,193,82,55,124,124,26,239,40,229,229,27,21,166,142,38,174,22,94,14,190,181,199,251,255,0,201,218,230,
25,62,95,158,210,120,188,173,168,212,225,142,196,250,87,3,231,90,153,227,101,142,88,39,116,83,70,230,61,134,206,107,
133,136,93,204,100,164,180,162,245,31,54,173,70,165,10,142,149,88,218,75,106,101,85,53,15,62,232,64,132,27,170,5,
213,33,27,160,38,232,8,189,208,132,220,40,8,84,14,86,64,16,16,120,32,8,0,64,79,20,1,0,228,128,114,64,
60,200,8,186,2,66,128,93,82,142,72,64,161,73,8,202,145,59,89,66,216,144,46,130,196,128,80,205,35,103,171,17,
48,23,126,249,217,242,127,223,234,90,116,180,158,173,135,99,26,42,140,111,47,165,238,253,125,221,37,44,93,216,7,106,
166,22,114,40,235,121,86,72,211,43,112,17,123,170,96,56,131,218,134,86,0,118,111,116,185,141,141,166,209,22,120,213,
79,234,135,29,22,187,207,155,151,157,105,117,175,244,53,251,142,202,158,92,225,175,18,244,121,190,183,87,7,175,168,185,
149,140,102,136,98,107,7,111,23,31,41,246,44,116,91,119,147,55,186,208,132,116,41,70,203,173,190,151,221,100,97,36,
146,179,71,18,77,178,3,184,171,98,41,22,242,143,74,196,217,234,49,88,45,151,56,122,36,110,55,64,157,140,209,204,
71,138,109,110,96,243,88,74,39,42,149,118,181,25,31,74,201,90,13,49,46,119,56,200,223,205,219,228,81,85,113,250,
125,125,230,202,152,24,213,73,225,245,190,24,247,113,244,109,233,53,11,92,211,187,108,183,93,51,173,149,41,71,106,34,
253,232,99,98,111,200,20,5,154,77,143,48,163,54,65,189,101,218,109,179,155,169,135,136,39,143,251,172,31,105,201,139,
209,212,213,226,255,0,125,98,74,114,208,11,78,166,56,93,167,183,253,213,141,75,237,49,173,131,113,179,131,186,123,63,
124,104,192,69,182,91,47,115,130,226,214,210,164,88,42,98,209,91,43,115,22,130,16,119,32,28,144,132,17,204,42,44,
65,227,193,8,57,40,5,213,1,0,64,59,138,1,201,0,28,16,14,123,32,29,200,7,4,4,241,64,69,247,64,79,
114,2,7,5,1,60,246,42,128,80,4,3,154,20,148,41,30,85,0,62,85,65,215,192,112,150,215,84,117,245,91,82,
199,241,174,109,172,246,95,179,180,174,14,51,18,233,45,24,125,38,122,109,206,100,145,199,84,117,177,26,169,71,111,59,
226,232,227,103,185,129,145,24,152,249,35,2,59,14,170,27,88,22,242,115,135,103,99,124,231,177,99,132,193,248,63,226,
84,215,47,119,234,109,221,6,232,222,47,251,46,19,205,164,181,106,213,123,123,163,205,194,108,186,114,231,18,231,92,158,
36,174,192,242,69,12,163,181,1,83,55,122,20,163,166,239,66,24,221,40,183,20,0,72,10,2,117,132,4,106,8,6,
161,220,128,106,8,6,160,128,106,29,200,82,11,129,236,64,46,222,228,3,197,238,64,71,139,220,128,139,55,185,6,177,
165,189,129,0,210,206,239,66,13,100,104,103,99,125,8,6,134,118,15,66,11,178,12,113,158,77,244,32,47,35,32,121,
110,152,152,219,11,27,14,43,8,198,219,89,201,196,86,141,75,104,198,214,49,245,81,246,55,208,178,56,215,99,169,143,
177,190,132,23,99,169,139,228,183,208,154,133,200,234,34,249,45,244,38,162,221,142,162,47,146,223,66,106,23,99,168,139,
228,183,208,154,134,147,30,15,23,201,111,161,53,11,177,224,241,124,150,250,16,93,143,7,139,228,183,208,130,236,120,60,
63,37,190,132,212,52,152,240,120,126,75,125,9,168,105,49,224,241,124,150,250,18,200,105,49,224,241,124,150,250,18,200,
105,49,224,240,252,150,250,16,186,76,120,60,63,37,190,132,38,147,30,15,15,201,111,161,6,147,30,15,15,201,111,161,
6,147,30,15,15,201,111,161,6,147,30,15,15,201,111,161,6,147,30,15,23,201,111,161,6,147,29,68,95,37,190,132,
26,76,117,17,124,150,250,19,80,210,99,168,139,177,190,132,178,46,147,39,168,139,177,190,132,178,26,76,117,17,118,55,
208,150,67,73,142,166,62,198,250,18,200,105,50,122,168,187,27,232,75,34,105,49,213,71,216,61,9,100,93,38,58,184,
251,2,89,13,38,58,184,251,2,89,13,38,79,87,31,99,82,200,154,76,104,103,99,125,9,100,52,152,208,206,192,150,
69,210,99,67,59,2,89,19,73,147,165,157,129,44,134,147,22,111,96,77,66,236,197,38,145,200,37,139,164,206,123,42,
75,36,15,99,180,185,183,179,135,47,104,238,90,106,81,141,72,232,201,106,57,216,44,125,108,21,85,90,132,173,37,251,
179,230,41,136,81,197,142,211,57,241,53,177,214,196,56,118,142,67,188,30,71,151,5,214,66,82,193,79,70,90,226,255,
0,127,249,61,222,34,157,29,211,225,188,53,21,163,94,28,31,14,135,192,248,30,166,120,231,177,241,202,232,222,210,215,
180,216,180,236,65,93,186,105,171,163,231,53,33,42,114,112,154,179,90,154,10,152,17,178,0,169,2,164,8,8,186,16,
2,128,95,126,196,4,161,64,66,4,3,146,2,46,80,17,186,2,124,232,1,64,79,36,2,234,0,168,8,8,64,77,
182,66,133,0,1,10,139,90,193,67,43,4,6,70,48,145,185,176,88,182,111,133,59,237,54,155,16,133,186,223,241,206,
237,31,36,118,249,123,22,151,45,39,101,176,236,233,225,213,5,167,61,175,103,50,227,233,124,28,91,74,187,109,192,85,
26,230,237,174,198,23,19,194,251,118,44,209,198,147,111,81,0,14,106,220,154,55,46,214,71,207,93,252,203,22,217,182,
20,233,240,220,218,131,14,150,118,117,173,179,34,189,186,199,139,15,32,237,62,69,166,117,227,7,103,183,136,231,225,178,
154,149,215,132,142,168,114,158,165,208,184,223,71,174,198,193,48,82,180,178,149,135,87,225,74,239,140,124,157,131,201,233,
90,237,41,235,159,87,239,105,207,110,142,21,56,225,214,190,25,61,190,174,8,174,141,124,230,163,238,237,199,53,181,106,
58,234,151,150,180,99,45,43,59,154,28,108,52,158,9,114,104,178,221,94,234,105,25,248,34,122,178,56,129,231,83,72,
203,193,53,180,24,100,23,218,228,118,21,116,209,30,30,107,128,196,70,251,139,44,147,56,242,130,225,5,150,225,186,183,
14,157,182,23,99,220,194,44,74,197,171,155,105,212,112,102,217,123,106,65,113,107,122,251,108,73,176,144,247,247,247,243,
230,180,164,225,171,131,220,118,114,156,113,41,201,175,226,117,41,116,243,241,62,30,30,51,158,242,253,103,80,32,240,181,
173,111,50,228,171,112,29,29,71,59,189,34,133,100,104,177,45,54,55,81,153,194,78,44,202,215,114,54,178,197,163,124,
39,192,204,173,107,108,88,241,226,159,160,246,133,173,190,20,114,227,8,181,163,45,143,247,116,96,149,143,138,83,27,248,
142,7,136,35,180,45,145,106,74,232,225,87,167,58,82,208,159,7,87,74,49,58,228,238,179,90,142,52,238,221,217,94,
123,172,141,118,43,192,165,204,109,97,229,66,88,33,8,191,122,160,142,74,145,142,93,232,66,16,18,160,35,146,0,168,
37,1,8,2,2,121,32,5,0,64,74,2,7,4,2,234,2,74,2,21,2,232,9,230,133,8,8,66,155,152,101,4,
152,150,34,202,102,29,32,248,207,119,201,104,226,87,31,17,93,81,131,147,59,60,163,44,158,99,137,142,30,58,150,214,
248,146,218,251,185,207,113,12,52,240,48,69,28,96,67,16,0,48,238,28,238,54,61,160,113,61,166,195,181,112,240,84,
101,55,225,234,109,224,253,251,143,75,186,108,194,150,22,154,203,48,106,201,45,125,28,93,47,107,46,233,139,156,92,231,
23,56,238,73,226,87,102,120,81,215,145,204,170,1,159,197,226,128,169,159,126,40,8,235,173,117,10,80,202,110,132,36,
77,222,128,158,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,
187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,
187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,
189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,
208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,
0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,0,235,187,208,14,187,189,1,142,89,110,
212,7,31,172,26,142,252,208,200,188,117,79,134,118,77,21,186,198,112,7,131,135,54,158,227,254,235,77,106,49,171,7,
9,29,134,89,153,85,203,241,17,196,82,224,218,184,215,10,125,37,51,29,28,53,116,172,198,168,193,179,128,235,71,62,
203,158,240,118,43,175,192,212,149,57,60,61,79,81,236,55,83,130,163,141,161,28,223,9,177,219,75,221,119,206,158,167,
234,60,194,237,79,0,74,164,8,7,145,82,21,66,4,4,243,64,56,160,39,107,32,27,160,35,146,1,116,1,0,64,
69,144,19,100,45,130,2,84,37,136,64,72,70,84,133,183,75,150,196,160,176,221,66,216,144,59,144,201,34,220,148,50,
177,45,23,61,202,54,101,8,221,157,10,122,96,35,53,19,55,96,60,86,159,194,60,188,203,141,82,166,189,24,157,238,
19,6,148,124,53,85,169,108,92,124,94,175,127,65,71,106,123,157,43,205,247,186,170,203,82,53,207,74,109,212,153,141,
206,61,131,181,102,145,162,82,108,134,67,44,191,17,164,221,28,212,118,146,24,122,149,126,130,51,54,130,81,109,69,161,
199,240,70,229,107,117,151,1,202,142,89,83,235,90,252,71,86,143,9,166,166,107,106,49,91,145,248,48,55,139,188,189,
129,113,42,226,103,63,54,143,89,232,240,57,38,31,12,149,108,199,103,4,22,215,211,196,140,115,212,190,105,44,26,24,
222,1,173,220,180,118,118,0,178,133,53,20,104,196,227,39,90,86,74,203,129,46,5,197,196,151,49,172,99,4,218,215,
62,75,173,186,71,5,210,77,236,191,111,232,88,48,22,157,113,151,19,194,230,214,244,40,223,19,50,141,52,211,210,141,
223,79,113,14,130,71,216,117,100,14,64,11,5,84,210,225,36,176,211,159,213,213,212,136,109,27,206,230,195,233,71,85,
18,56,9,61,123,12,189,68,77,216,53,222,82,86,26,114,103,33,97,169,71,98,126,182,52,51,177,190,116,187,30,14,
28,69,221,69,36,142,33,144,56,187,179,171,55,31,66,197,85,75,107,237,55,79,1,58,141,168,65,223,138,206,254,227,
31,129,60,131,120,100,32,113,187,9,178,207,194,174,51,142,176,19,123,96,245,115,62,227,27,232,220,199,233,45,117,237,
176,55,11,37,86,231,30,166,94,224,236,215,188,192,234,103,128,72,4,129,203,152,91,21,68,113,103,132,146,214,145,93,
199,122,200,212,174,140,143,133,147,196,222,174,205,148,11,27,157,159,236,43,5,39,7,175,103,184,228,84,161,10,240,90,
26,167,248,187,159,23,30,195,79,69,182,45,32,131,189,214,251,157,99,167,109,77,21,45,32,94,219,18,173,205,82,131,
90,201,6,199,146,22,38,88,228,13,26,72,223,151,177,107,148,110,114,168,213,81,86,102,119,14,186,29,58,124,97,241,
46,126,133,130,122,44,229,206,62,26,26,54,214,182,119,126,248,77,18,237,200,34,221,221,139,145,99,166,114,215,173,16,
75,109,176,55,237,186,107,35,113,182,205,101,75,65,224,119,86,230,46,10,91,10,216,240,89,26,173,98,168,98,73,227,
178,164,33,8,45,220,130,196,88,37,201,96,168,34,200,44,55,66,4,2,200,5,141,208,4,1,0,186,2,110,128,112,
64,16,13,144,11,160,23,64,16,161,0,226,161,81,237,178,253,3,176,252,174,236,76,134,245,213,46,13,141,174,28,69,
236,209,231,55,62,64,186,76,76,252,99,18,176,235,98,253,190,195,234,57,30,21,100,217,29,76,218,167,210,158,197,205,
178,43,214,245,244,35,59,228,12,2,54,184,184,51,109,71,240,143,51,231,55,43,187,73,37,101,176,249,125,74,146,169,
55,82,110,237,235,102,35,55,122,24,17,215,110,168,33,210,237,100,5,122,237,248,160,29,105,28,208,20,235,174,160,39,
174,61,170,129,215,30,210,128,117,199,180,160,29,113,237,40,7,92,123,74,1,215,30,210,128,117,199,180,160,29,113,237,
40,7,92,123,74,1,215,30,210,128,117,199,180,160,29,113,237,40,7,92,123,74,1,215,30,210,128,117,199,180,160,29,
113,237,40,7,92,123,74,1,215,30,210,128,117,199,180,160,29,113,237,40,7,92,123,74,1,215,30,210,128,117,199,180,
160,29,113,237,40,7,92,123,74,1,215,30,210,128,117,199,180,160,29,113,237,40,7,92,123,74,1,215,30,210,128,117,
199,180,160,29,113,237,40,7,92,123,74,1,215,30,210,128,117,199,180,160,29,113,237,40,7,92,123,74,1,215,30,210,
128,117,199,180,160,29,113,237,40,7,92,123,74,1,215,30,210,128,117,199,180,160,29,113,237,40,7,92,123,74,1,215,
30,210,128,117,199,180,160,29,113,237,40,7,92,123,74,1,215,30,210,128,117,199,180,160,29,113,237,40,7,92,123,74,
1,215,30,210,128,163,230,58,120,160,57,122,205,208,18,30,160,58,248,44,204,125,68,148,19,52,62,41,218,108,211,219,
109,199,156,125,33,117,89,149,38,146,173,29,168,247,251,137,199,198,115,158,91,93,94,19,77,164,250,53,175,90,215,210,
143,45,136,209,191,15,197,38,164,121,191,86,235,3,218,56,131,232,92,250,21,85,90,106,107,132,242,121,182,95,44,191,
23,83,11,47,170,250,214,212,253,104,213,91,142,184,148,4,30,22,186,164,99,107,32,28,80,131,100,4,32,39,100,4,
168,8,227,183,5,64,228,128,40,7,149,80,47,216,16,163,138,1,109,248,160,37,64,45,217,197,46,91,18,55,80,182,
39,116,50,176,230,130,196,134,246,168,217,148,97,114,77,134,202,25,187,45,69,154,53,27,52,35,50,74,250,145,189,75,
71,96,100,145,160,233,229,223,200,46,53,74,188,8,238,112,88,13,78,164,214,207,221,140,243,72,231,128,219,240,250,79,
51,251,22,184,70,218,206,110,34,171,154,209,253,223,247,169,115,26,207,37,198,192,108,22,228,172,117,245,36,228,236,182,
22,99,67,120,177,164,247,172,91,185,178,156,20,120,46,205,186,106,122,170,217,196,80,182,246,23,36,155,53,131,180,246,
5,166,164,225,77,105,72,236,176,184,108,70,50,106,149,37,179,169,46,55,192,145,214,101,60,116,96,134,19,43,237,99,
33,218,254,65,200,125,61,171,132,230,234,109,212,122,74,120,88,96,213,163,231,62,62,238,37,218,248,120,141,105,26,250,
137,44,9,113,236,237,91,162,212,17,193,171,9,226,37,109,165,134,26,240,208,103,97,137,182,191,223,72,140,125,54,186,
197,226,23,213,119,232,215,238,51,89,76,210,78,170,209,95,204,212,87,109,174,82,216,115,45,174,190,159,200,208,249,45,
232,22,250,86,95,197,123,34,251,23,188,212,150,6,22,211,175,31,86,148,189,202,221,166,118,85,96,173,110,245,117,30,
70,82,91,235,122,214,233,226,31,213,94,215,232,114,225,141,202,98,181,213,151,170,149,189,243,30,27,129,106,241,165,196,
28,59,160,96,250,220,83,193,98,56,151,91,238,15,49,201,239,174,85,31,251,34,189,243,102,103,205,151,156,192,89,83,
136,70,238,201,96,14,31,229,43,5,12,82,122,212,95,67,239,57,83,196,100,114,138,113,169,82,47,249,160,159,225,127,
3,11,142,24,242,68,85,241,11,155,90,77,81,31,165,165,102,188,42,250,81,248,252,78,44,222,95,63,238,171,175,93,
225,239,139,247,134,210,57,205,188,126,14,246,252,161,86,210,15,210,17,213,75,109,253,151,220,88,224,92,149,225,162,215,
26,169,23,255,0,37,238,56,190,249,87,56,127,13,169,35,251,215,123,87,63,197,233,175,170,186,145,228,252,175,140,127,
231,73,255,0,185,247,151,102,45,136,54,199,195,170,27,110,22,148,236,177,120,106,111,234,174,163,108,51,188,108,108,252,
52,151,251,153,152,99,120,128,27,86,75,126,37,174,177,105,242,2,22,15,9,75,146,114,163,186,28,114,90,171,59,241,
59,53,234,77,21,247,213,207,113,235,169,233,100,190,229,218,52,59,210,219,43,226,201,125,22,215,111,188,199,203,82,155,
254,45,56,75,158,218,47,174,54,247,25,252,39,11,170,111,223,105,101,133,252,53,68,240,235,121,141,174,60,235,95,131,
173,13,146,191,79,232,114,188,111,46,197,47,226,82,112,124,113,105,246,74,215,94,176,204,53,178,2,105,234,161,150,199,
118,19,213,187,208,118,62,98,143,17,111,164,154,237,93,157,197,167,148,42,137,248,10,145,151,51,243,95,84,181,63,84,
138,212,209,61,167,171,169,141,208,203,111,21,207,109,143,159,180,119,133,105,213,79,92,29,209,175,23,151,206,63,195,175,
23,9,112,54,173,215,198,185,213,237,206,142,108,212,242,178,82,201,90,90,240,47,191,49,220,185,81,154,106,232,232,43,
225,106,66,122,21,21,153,129,204,34,247,22,242,173,137,156,89,66,219,72,109,239,186,51,24,237,214,110,70,65,182,163,
231,90,100,184,142,206,148,175,180,173,77,51,100,119,88,13,156,77,141,248,95,253,213,133,75,106,48,197,225,21,71,225,
19,179,123,122,127,83,65,204,115,28,90,230,144,87,33,52,245,163,166,157,57,65,232,201,107,32,113,84,197,22,179,92,
222,64,169,173,27,109,25,174,38,99,115,11,77,136,89,39,115,143,56,56,187,50,188,149,49,39,146,17,162,44,132,176,
226,133,33,9,96,169,44,54,178,11,11,5,72,6,232,66,16,14,104,2,2,16,19,116,1,0,64,62,180,1,0,64,
79,145,10,60,170,3,37,60,79,168,170,142,8,254,52,143,12,30,82,108,177,156,212,34,228,248,13,248,90,18,196,85,
133,24,109,147,73,122,221,143,163,99,207,101,20,148,56,100,86,17,211,67,214,88,118,129,161,191,234,43,164,201,160,234,
74,120,137,109,127,249,103,211,247,202,175,28,45,60,46,83,75,232,193,93,250,188,216,251,155,56,102,107,183,138,239,143,
148,20,50,223,154,2,189,105,191,20,0,200,109,197,1,6,68,5,76,133,1,82,242,128,117,133,0,235,15,114,1,214,
30,228,3,172,61,200,7,88,123,144,14,176,247,32,29,97,238,64,58,195,220,128,117,135,185,0,235,15,114,1,214,30,
228,3,172,61,200,7,88,123,144,14,176,247,32,29,97,238,64,58,195,220,128,117,135,185,0,235,15,114,1,214,30,228,
3,172,61,200,7,88,123,144,14,176,247,32,29,97,238,64,58,195,220,128,117,135,185,0,235,15,114,1,214,30,228,3,
172,61,200,7,88,123,144,14,176,247,32,29,97,238,64,58,195,220,128,117,135,185,0,235,15,114,1,214,30,228,3,172,
61,200,7,88,123,144,14,176,247,32,29,97,238,64,58,195,220,128,117,135,185,0,235,15,114,1,214,30,228,3,172,61,
200,7,88,123,144,14,176,247,32,29,97,238,64,58,195,220,128,117,135,185,0,235,15,114,1,214,30,228,3,172,61,200,
7,88,123,144,14,176,247,32,33,242,27,32,57,229,198,254,116,0,63,189,64,102,134,169,208,76,201,152,124,104,220,30,
60,198,235,10,144,85,32,224,248,78,86,7,21,44,38,34,158,34,27,98,211,234,58,217,230,146,50,250,28,78,47,137,
60,122,9,242,110,62,131,244,46,163,39,170,210,157,23,181,51,232,219,227,96,161,41,97,179,10,123,42,70,221,90,215,
99,236,60,128,93,217,243,1,201,66,132,1,83,18,16,18,44,128,95,107,160,8,5,212,176,10,130,59,208,11,32,36,
40,84,130,11,18,134,86,10,11,14,72,91,19,100,45,137,66,216,40,11,134,129,185,10,54,110,140,45,174,64,146,124,
157,137,96,228,217,45,99,158,224,26,46,163,118,50,133,57,73,217,27,180,240,253,241,172,96,212,247,27,5,162,115,213,
119,176,237,112,184,127,57,66,10,242,103,70,166,209,192,202,120,200,45,111,23,15,194,113,226,127,96,238,92,90,122,219,
147,59,204,93,169,211,141,24,108,91,95,27,225,127,5,205,210,104,155,146,120,174,65,212,187,182,204,208,211,57,250,158,
65,13,11,9,84,182,163,147,67,6,231,121,53,100,117,240,236,33,181,50,25,31,226,66,207,143,33,23,3,184,118,187,
185,112,171,226,156,53,45,175,247,212,122,124,175,34,88,153,57,203,84,22,215,192,185,151,28,185,182,113,157,199,83,199,
22,31,104,67,41,105,26,237,228,148,128,9,237,39,240,143,145,117,234,110,83,243,181,203,137,126,245,30,182,120,106,116,
176,246,165,106,116,147,219,39,107,190,54,246,201,244,39,109,137,28,106,172,83,14,166,187,97,138,74,199,95,227,59,239,
108,251,71,232,92,234,120,106,179,215,39,163,218,251,143,49,140,206,112,56,107,198,148,93,87,198,252,216,254,103,216,115,
100,198,171,8,115,97,123,105,218,119,211,3,116,91,244,184,253,43,149,28,36,54,181,126,157,127,161,208,85,221,6,41,
167,26,114,208,79,130,43,71,183,233,118,156,217,166,50,63,83,220,94,239,148,227,115,233,43,149,24,217,89,29,21,122,
238,164,180,164,238,248,222,190,214,83,81,28,77,202,202,198,157,38,182,149,46,39,130,182,49,115,111,97,118,146,210,9,
117,136,244,133,139,214,108,139,113,214,222,178,193,227,115,185,239,82,198,106,167,9,140,200,73,236,89,104,154,93,93,101,
117,121,10,182,53,185,92,194,28,71,11,173,150,56,170,111,128,184,117,202,150,54,169,220,177,61,235,27,25,182,47,183,
122,88,169,150,14,60,65,81,163,56,200,219,138,103,1,177,30,64,86,153,65,29,141,28,67,91,14,173,30,41,52,44,
234,140,133,209,124,135,89,205,244,27,133,196,171,135,140,157,237,175,180,244,120,12,226,173,24,248,55,43,199,137,217,174,
167,117,238,58,127,240,188,66,6,176,198,216,30,54,241,26,92,223,152,77,199,232,159,50,225,255,0,26,139,189,239,239,
235,239,71,162,255,0,211,179,10,106,14,42,13,113,43,199,217,110,235,253,146,245,28,140,67,3,150,0,30,214,130,199,
124,71,176,234,99,252,135,183,184,238,185,180,49,138,90,158,222,211,204,102,123,156,169,65,105,165,230,189,141,59,197,244,
62,62,103,102,184,142,68,148,210,70,108,230,16,185,177,168,158,195,204,85,193,212,166,252,229,96,219,134,219,177,24,141,
210,177,184,210,38,132,151,92,216,0,225,126,33,105,126,107,59,56,90,172,27,126,191,223,55,1,165,35,55,44,126,246,
224,224,183,197,240,163,171,173,79,108,39,175,137,154,175,137,204,223,136,237,11,106,146,103,93,82,132,161,175,128,167,5,
145,171,97,145,164,56,105,119,14,75,23,171,90,55,193,169,45,25,24,156,194,195,98,179,77,51,141,58,110,14,204,173,
213,48,33,12,108,73,221,10,200,66,4,33,8,9,84,50,57,33,5,144,133,85,33,40,7,153,0,64,16,4,1,0,
64,16,4,40,64,118,242,140,66,108,233,135,177,192,16,36,46,220,118,2,127,98,224,102,146,209,194,205,243,30,179,112,
180,85,108,247,11,23,179,74,253,73,191,129,223,199,230,215,153,171,129,55,208,230,68,60,141,104,253,164,172,50,136,232,
225,98,248,238,251,78,70,248,117,221,92,250,180,120,33,163,30,164,190,44,229,107,178,236,143,20,84,188,91,138,2,186,
208,0,253,144,16,93,205,1,26,208,16,93,222,128,106,64,53,161,6,180,3,90,1,173,0,214,128,107,64,53,160,26,
208,13,104,6,180,3,90,1,173,0,214,128,107,64,53,160,26,208,13,104,6,180,3,90,1,173,0,214,128,107,64,53,
160,26,208,13,104,6,180,3,90,1,173,0,214,128,107,64,53,160,26,208,13,104,6,180,3,90,1,173,0,214,128,107,
64,53,160,26,208,13,104,6,180,3,90,1,173,0,214,128,107,64,53,160,26,208,13,104,6,180,3,90,1,173,0,214,
128,171,221,183,20,41,160,95,227,32,36,59,126,40,11,135,237,186,3,213,98,173,240,238,137,104,234,156,53,62,7,180,
23,118,88,150,123,23,159,195,191,5,152,206,28,119,239,62,193,155,199,199,183,23,135,196,189,110,155,138,191,67,113,238,
60,39,2,189,1,242,13,132,161,66,16,142,104,7,36,1,0,66,14,104,81,201,8,16,11,27,33,108,72,80,164,240,
64,20,40,230,133,36,93,10,77,148,50,72,146,15,145,46,101,97,164,158,9,112,162,222,194,237,104,3,126,43,22,205,
209,130,91,69,156,227,176,37,46,144,209,114,216,140,141,128,223,198,54,238,11,23,62,35,116,48,206,254,113,178,198,15,
138,208,181,55,194,115,225,5,244,81,191,79,23,131,192,102,120,241,156,60,95,39,251,240,244,174,52,229,166,244,81,220,
97,104,248,189,63,11,53,173,236,232,253,118,116,92,198,226,249,121,44,149,162,106,155,157,83,36,80,6,157,219,115,110,
205,150,50,157,205,180,112,234,47,90,214,122,44,35,2,53,145,120,93,107,186,154,54,113,145,198,218,187,135,181,117,152,
172,103,131,122,20,245,201,158,231,35,220,219,198,71,198,113,111,70,138,218,222,171,244,119,245,107,54,177,28,106,138,150,
17,6,31,3,11,35,217,142,123,118,31,154,223,218,86,170,24,74,147,122,85,30,183,251,219,220,115,243,93,208,97,48,
212,213,28,20,22,140,118,54,181,122,163,241,151,81,228,107,43,170,107,38,50,84,204,231,186,247,220,222,222,69,220,210,
165,26,106,209,71,205,49,217,133,124,92,244,235,205,183,251,217,196,104,73,45,201,181,188,188,215,33,68,233,234,214,187,
49,23,146,56,172,210,56,210,155,100,54,252,149,17,185,36,139,217,16,147,87,177,26,141,184,37,140,116,172,27,114,127,
246,17,136,221,178,28,242,123,149,72,198,117,46,99,212,110,178,177,169,74,236,155,146,161,83,185,69,145,164,145,123,168,
102,155,70,70,238,44,61,11,22,111,135,157,168,181,187,202,134,118,0,110,129,35,32,113,31,238,177,177,181,54,140,141,
121,237,243,44,90,57,16,155,55,105,186,219,23,54,250,70,250,173,193,113,231,109,135,109,133,240,159,73,108,227,61,21,
30,45,28,49,152,156,219,135,15,31,172,241,181,121,71,2,62,145,200,174,178,174,21,201,233,30,227,1,158,66,140,93,
38,174,158,219,235,191,74,216,215,106,224,102,73,232,162,175,132,203,65,11,95,35,65,38,154,67,119,1,218,195,248,99,
187,136,239,88,194,172,169,59,84,122,184,251,248,189,198,236,78,2,158,62,14,120,56,94,75,234,61,111,166,47,235,174,
103,231,46,115,207,79,134,189,142,63,122,45,35,123,118,133,217,194,186,124,39,137,196,229,51,131,126,101,154,53,26,195,
27,249,243,22,91,155,186,58,216,193,211,145,105,98,235,162,187,109,168,110,44,45,117,35,45,23,172,206,181,31,11,11,
173,171,97,168,183,29,97,141,209,180,238,91,232,89,41,51,84,233,69,235,177,94,164,113,107,190,133,116,204,22,31,133,
50,198,59,199,164,144,224,166,149,153,147,165,120,217,235,49,58,153,224,248,182,112,34,225,102,170,46,19,141,60,28,211,
243,117,148,234,102,254,166,79,154,86,90,113,227,53,120,189,94,67,234,100,248,53,69,255,0,120,151,230,21,60,36,120,
203,226,149,253,27,234,101,29,20,140,248,241,189,190,86,144,178,82,79,99,53,206,140,225,244,226,215,168,169,27,108,169,
172,143,50,16,32,176,64,16,150,34,219,43,114,88,142,229,72,56,132,3,185,8,66,2,80,4,3,204,128,4,3,146,
20,114,66,30,143,35,16,51,221,16,60,14,177,254,66,186,188,227,252,36,253,94,243,221,111,112,215,202,28,61,255,0,
155,240,179,111,48,23,51,53,226,98,223,206,73,250,2,219,150,127,132,167,208,112,119,116,154,207,241,105,242,190,8,230,
117,155,112,92,243,201,149,50,219,146,2,12,187,218,200,8,235,79,98,136,14,180,145,193,80,71,89,183,5,1,83,34,
160,158,177,64,58,196,214,7,88,154,192,235,19,88,29,98,107,3,172,77,96,117,137,172,14,177,53,129,214,38,176,58,
196,214,7,88,154,192,235,19,88,29,98,107,3,172,77,96,117,137,172,14,177,53,129,214,38,176,58,196,214,7,88,154,
192,235,19,88,29,98,107,3,172,77,96,117,137,172,14,177,53,129,214,38,176,58,196,214,7,88,154,192,235,19,88,29,
98,107,3,172,77,96,117,137,172,14,177,53,129,214,38,176,58,196,214,7,88,154,192,235,19,88,29,98,107,3,172,77,
96,117,137,172,14,177,53,129,214,38,176,58,196,214,7,88,154,192,235,19,88,29,98,107,3,172,77,96,117,137,172,14,
177,53,129,214,38,176,58,196,214,7,88,154,192,235,19,88,29,98,107,3,172,77,96,171,164,217,80,105,234,241,183,66,
22,5,10,92,111,183,5,1,236,31,118,244,40,224,71,25,248,158,127,125,94,127,110,107,234,248,31,97,87,142,224,117,
173,179,255,0,253,15,6,126,50,244,8,248,251,218,21,4,243,64,57,168,8,84,4,1,0,64,57,160,39,110,196,40,
82,224,159,42,134,86,22,65,98,64,184,66,164,72,5,75,153,40,179,35,33,146,67,226,48,187,200,22,46,73,109,55,
83,161,57,253,21,115,48,165,144,11,187,75,124,165,97,225,23,1,203,88,42,139,92,172,189,102,70,210,53,199,247,208,
124,141,43,7,85,174,3,145,28,2,151,214,236,102,118,80,52,184,93,210,105,254,203,45,245,172,29,102,114,161,150,70,
254,115,118,232,239,39,222,230,147,112,37,119,103,0,167,135,51,242,82,110,234,239,168,179,105,28,210,65,210,209,222,224,
63,106,142,170,51,142,6,81,186,118,94,181,222,102,20,116,246,0,204,226,238,122,56,45,110,172,184,142,74,192,81,181,
156,238,248,109,176,205,77,135,197,36,196,14,176,52,11,184,151,13,135,163,154,194,165,118,145,202,194,101,116,234,84,178,
189,150,183,175,244,225,224,55,230,167,130,89,8,111,91,110,64,145,127,171,130,227,66,114,138,215,99,186,175,134,163,86,
77,71,74,222,174,237,136,219,161,194,104,100,147,76,207,125,173,177,107,133,135,208,181,86,196,212,75,205,59,28,187,35,
194,84,149,170,183,110,102,187,142,219,112,204,22,135,247,77,108,82,27,111,28,79,125,204,157,228,91,96,186,247,136,175,
87,204,166,250,95,17,235,99,147,229,56,31,237,24,184,189,95,70,45,221,203,213,101,101,210,113,241,140,90,90,231,141,
78,234,226,97,241,35,102,205,111,155,246,174,118,23,12,169,108,214,207,49,159,231,149,49,205,105,59,69,108,75,82,94,
175,137,230,170,37,115,228,46,60,215,107,8,164,172,120,28,85,121,78,78,76,213,115,137,231,193,109,72,235,167,38,204,
69,132,157,130,206,231,29,211,111,98,2,39,19,114,142,72,145,161,38,245,150,32,52,16,7,144,41,180,218,210,138,105,
35,9,189,245,27,172,209,198,146,119,187,28,80,150,185,83,176,84,194,90,145,140,241,89,26,88,84,192,130,133,214,77,
144,88,150,183,125,197,202,141,155,35,29,122,209,144,54,223,24,125,43,22,205,170,54,218,139,150,220,93,191,254,165,141,
205,186,23,87,69,219,11,173,114,91,110,243,186,197,200,219,26,14,218,217,126,169,160,92,188,249,0,246,172,116,153,187,
192,197,45,111,179,188,189,227,109,128,14,113,231,114,7,212,166,182,108,78,156,117,36,219,245,47,113,97,35,9,23,134,
227,189,196,143,66,142,47,140,217,26,177,111,92,53,116,183,216,109,195,51,1,27,1,203,99,97,244,173,51,139,59,42,
21,226,173,171,171,245,58,212,53,242,83,189,174,134,96,210,15,7,112,31,251,238,92,42,212,20,245,73,30,151,45,204,
231,135,106,84,167,103,207,251,237,71,161,142,86,99,77,183,222,226,170,2,250,136,217,222,94,223,175,202,186,217,69,225,
185,226,123,90,53,225,157,46,8,213,90,239,192,251,253,235,134,235,89,194,173,194,230,108,206,138,122,96,92,55,224,44,
123,193,11,176,163,137,139,87,139,60,134,97,147,85,140,221,58,212,245,254,245,166,184,56,172,104,182,130,62,183,75,92,
246,91,128,27,155,174,67,174,237,118,116,240,203,33,167,104,182,187,77,122,186,8,88,238,180,57,246,113,236,2,199,177,
109,165,89,189,71,11,29,150,82,166,252,34,110,207,161,89,154,172,101,35,29,227,70,242,127,180,253,190,128,182,183,55,
177,157,124,33,134,131,243,162,223,75,238,70,78,174,136,238,41,252,250,201,88,233,84,227,55,120,44,36,181,170,125,175,
244,50,177,148,108,248,172,140,30,246,92,253,43,9,57,189,172,228,83,167,133,135,209,138,234,239,45,36,172,49,134,196,
231,177,195,129,22,3,201,183,5,35,23,123,179,101,90,209,113,209,166,218,126,174,173,91,13,87,202,72,177,157,231,186,
228,219,233,91,84,121,142,186,165,102,214,185,190,222,243,9,145,192,16,215,190,199,136,185,246,173,138,60,103,21,213,105,
90,45,254,253,101,91,83,35,70,210,63,231,21,93,52,248,12,35,139,156,118,73,245,178,174,234,228,55,145,140,113,59,
146,91,99,233,10,171,199,97,174,78,21,93,230,147,191,54,190,181,99,25,162,137,224,245,114,24,221,216,239,25,190,145,
184,89,170,173,109,87,52,75,47,167,63,161,45,23,207,173,117,173,107,169,154,211,211,77,1,251,227,8,7,131,198,237,
62,66,182,194,164,101,176,224,98,48,149,112,239,207,90,184,246,167,208,246,24,118,89,156,98,59,208,140,132,49,97,82,
5,65,27,221,8,60,200,2,16,32,8,81,193,0,64,20,7,99,43,212,10,108,223,65,49,117,135,90,24,79,231,109,
251,87,11,49,134,158,26,113,230,247,30,155,113,184,149,134,206,176,213,91,178,210,75,218,213,241,59,25,161,142,135,53,
213,131,252,168,100,187,247,182,199,233,11,86,81,61,44,52,87,21,209,216,111,135,135,116,115,202,178,127,93,70,93,150,
247,163,139,126,251,46,204,241,5,73,64,80,148,4,106,178,128,146,228,4,23,119,170,10,234,64,53,32,26,144,13,72,
6,164,3,82,1,169,0,212,128,106,64,53,32,26,144,13,72,6,164,3,82,1,169,0,212,128,106,64,53,32,26,144,
13,72,6,164,3,82,1,169,0,212,128,106,64,53,32,26,144,13,72,6,164,3,82,1,169,0,212,128,106,64,53,32,
26,144,13,72,6,164,3,82,1,169,0,212,128,106,64,53,32,26,144,13,72,6,164,3,82,1,169,0,212,128,106,64,
53,32,26,144,13,72,6,164,3,82,1,169,1,14,118,200,13,107,248,200,11,180,216,242,64,92,27,110,160,61,158,62,
225,67,209,94,25,64,127,124,148,181,196,30,60,11,207,235,5,231,176,107,194,230,21,42,112,43,247,31,100,221,44,150,
3,114,24,60,19,250,83,209,126,249,63,122,60,23,18,189,17,241,192,128,148,3,154,1,196,32,33,0,64,74,20,40,
9,80,160,33,73,178,25,88,144,46,161,82,51,67,79,36,215,45,0,52,113,113,216,5,132,170,40,237,57,116,48,147,
173,173,108,227,224,55,163,166,137,131,226,117,142,249,78,225,232,246,174,60,170,73,243,29,189,60,37,56,112,105,62,55,
221,222,89,207,32,110,120,114,28,20,72,206,115,107,105,2,66,47,98,66,186,38,49,170,209,34,115,171,107,147,244,41,
160,100,177,13,61,90,203,9,67,183,32,121,20,209,177,154,172,165,173,151,107,154,119,13,62,126,11,22,153,186,50,139,
215,98,197,219,88,1,190,219,13,212,72,206,82,226,37,172,121,120,0,31,32,81,180,101,8,77,187,35,177,19,58,138,
97,16,248,220,92,71,50,184,82,150,148,180,143,79,70,159,129,165,224,214,222,30,159,208,217,163,195,166,170,149,140,104,
62,54,192,1,114,124,203,85,90,241,130,109,156,252,6,85,87,21,56,194,43,111,91,245,126,209,234,34,194,233,176,122,
82,247,74,195,84,71,138,28,53,6,30,219,14,37,117,50,196,79,17,43,37,230,251,207,161,80,201,240,249,61,23,55,
36,234,240,93,93,46,123,45,175,176,243,21,218,165,157,242,203,92,201,30,79,140,93,123,174,214,141,146,178,141,145,243,
252,203,74,165,73,84,169,89,74,79,109,206,92,176,181,224,147,87,29,239,195,67,183,250,23,46,51,107,234,251,143,61,
94,132,103,123,213,93,82,238,53,77,43,92,73,235,162,184,237,36,126,197,187,194,53,192,117,239,5,25,95,207,90,186,
87,192,199,37,24,140,106,123,157,219,179,9,30,149,146,171,165,176,209,87,47,84,213,228,251,25,133,194,22,236,53,95,
182,193,108,90,71,22,74,148,118,95,171,245,32,245,68,14,254,100,162,185,140,188,27,93,230,34,227,168,88,109,220,179,
177,199,114,119,213,176,169,113,59,106,216,241,178,202,198,167,38,245,92,198,238,39,115,117,146,52,207,164,198,91,216,86,
73,154,101,30,34,133,164,113,86,230,167,27,109,32,13,236,173,204,82,34,200,44,102,107,3,69,221,111,40,43,6,238,
114,35,5,21,118,88,105,107,69,207,61,128,33,77,102,212,163,21,173,150,107,162,191,197,177,242,168,211,50,140,169,223,
103,239,169,146,28,192,14,130,65,231,109,129,242,41,103,194,100,167,21,244,94,190,174,162,205,121,59,141,188,156,84,113,
54,70,163,122,209,23,183,61,149,49,189,137,227,176,80,187,76,173,141,220,246,35,180,217,96,228,114,97,78,94,179,60,
116,207,46,241,158,200,129,230,242,126,160,10,193,212,92,26,206,93,60,36,219,243,154,138,227,125,201,55,216,116,105,104,
181,22,159,15,166,32,30,215,11,122,66,226,212,173,111,170,251,59,206,243,5,151,233,52,252,60,62,247,198,40,237,210,
67,77,78,240,247,84,57,238,105,252,7,105,30,91,238,184,21,39,41,234,72,245,184,42,20,48,237,74,85,27,107,137,
217,117,235,61,53,45,78,27,91,75,224,213,12,104,249,46,14,4,95,246,21,212,212,167,86,156,180,226,123,252,22,47,
3,141,165,226,245,210,230,119,79,255,0,15,213,102,113,241,108,39,193,164,36,180,152,206,237,219,99,228,60,138,231,97,
177,58,107,156,242,249,222,73,226,210,110,222,111,7,254,120,31,97,200,117,63,93,170,7,181,207,105,22,55,62,48,239,
243,46,106,158,143,156,143,51,60,42,171,122,83,87,79,111,26,255,0,193,197,158,130,88,166,116,96,18,90,108,89,207,
253,215,58,21,148,149,207,43,137,203,42,82,155,130,91,54,174,31,212,209,113,45,219,97,191,98,228,109,58,121,55,16,
29,191,17,126,102,215,75,21,76,202,28,90,5,246,61,161,98,213,206,68,101,163,180,215,168,7,86,177,184,60,109,218,
182,65,240,28,28,76,93,244,215,15,188,215,185,190,251,173,150,56,90,76,155,19,185,244,161,82,185,60,56,222,232,85,
171,105,96,251,112,224,177,104,217,26,150,216,92,73,169,133,167,118,158,35,145,242,133,141,173,172,218,170,93,52,246,62,
175,90,48,62,136,184,142,160,18,126,65,227,230,237,91,85,91,125,35,135,83,47,114,254,231,95,55,119,31,191,164,212,
34,219,29,136,59,133,186,231,90,227,109,69,8,84,214,209,8,75,5,110,98,16,4,4,89,82,11,160,8,2,0,128,
33,11,70,247,71,43,95,25,33,205,33,192,142,68,44,100,147,77,51,109,26,146,167,53,56,109,78,235,212,123,140,206,
91,89,71,65,140,194,46,217,99,13,121,28,175,184,250,117,5,210,229,77,210,156,240,242,224,62,155,187,234,107,31,133,
195,102,212,150,169,43,63,94,181,212,238,143,48,77,130,239,15,150,148,46,219,138,128,165,213,4,93,64,11,172,128,139,
170,8,186,1,115,218,128,92,246,160,23,61,168,5,207,106,1,115,218,128,92,246,160,23,61,168,5,207,106,1,115,218,
128,92,246,160,23,61,168,5,207,106,1,115,218,128,92,246,160,23,61,168,5,207,106,1,115,218,128,92,246,160,23,61,
168,5,207,106,1,115,218,128,92,246,160,23,61,168,5,207,106,1,115,218,128,92,246,160,23,61,168,5,207,106,1,115,
218,128,92,246,160,23,61,168,5,207,106,1,115,218,128,92,246,160,23,61,168,5,207,106,1,115,218,128,92,246,160,23,
61,168,5,207,106,1,115,218,128,92,246,160,23,61,168,5,207,106,1,115,218,128,92,246,160,23,61,168,5,207,106,1,
115,218,128,92,246,160,23,61,168,5,207,106,1,115,218,128,92,246,160,32,147,100,6,30,104,9,8,13,220,54,145,213,
248,164,20,141,254,81,224,19,216,56,147,232,186,209,136,170,169,83,148,248,142,207,39,192,75,31,141,165,134,143,214,106,
253,28,47,168,237,231,186,225,54,45,79,69,31,196,167,142,246,236,46,229,232,1,117,185,53,29,26,114,168,246,183,238,
253,79,111,190,78,98,171,99,41,97,33,244,105,199,182,93,201,35,201,46,228,249,169,40,82,80,16,128,32,36,113,64,
20,40,70,16,230,161,145,32,119,33,108,77,172,133,72,187,90,77,128,4,223,146,197,179,100,98,229,169,29,74,124,62,
56,154,31,85,103,73,202,46,67,243,173,207,184,46,36,235,185,106,134,206,62,238,243,208,225,178,184,81,90,120,157,114,
228,241,127,87,63,242,175,95,17,154,93,143,140,5,199,32,56,126,192,181,199,152,229,214,118,122,246,251,190,11,160,194,
231,155,88,95,138,216,145,196,157,71,176,161,36,239,178,200,214,219,42,90,92,57,149,83,177,174,80,114,216,3,29,111,
216,165,209,85,57,88,202,208,27,185,227,216,22,47,89,200,138,81,214,203,13,200,60,249,223,146,134,197,172,205,27,13,
245,90,227,185,107,147,224,57,84,169,191,165,99,163,65,8,39,172,112,225,179,64,92,106,211,224,59,204,178,130,127,196,
151,168,239,225,216,68,245,210,142,174,61,135,23,184,108,23,93,95,21,26,75,91,61,158,85,145,86,199,77,104,45,75,
107,123,23,239,180,244,50,58,151,2,164,45,167,26,231,119,199,149,219,159,253,247,46,178,42,120,169,94,91,56,143,111,
82,88,124,138,142,141,13,115,123,100,255,0,125,135,149,196,49,73,170,53,29,79,147,125,239,255,0,187,46,226,134,30,
48,230,62,115,153,231,21,49,23,119,111,247,212,112,230,156,220,135,61,167,184,27,255,0,178,236,35,3,200,87,196,235,
179,127,31,208,214,116,252,245,111,195,135,5,177,64,225,79,19,195,114,158,18,224,110,28,238,254,245,151,131,70,159,27,
146,122,153,81,51,131,133,174,28,123,200,37,93,20,107,85,228,158,173,189,45,16,231,180,220,22,89,195,153,227,233,10,
164,209,37,82,50,218,181,254,248,87,196,215,144,29,200,55,29,157,139,98,56,85,34,246,163,17,6,194,203,51,140,211,
224,40,226,65,23,224,170,214,107,155,113,212,202,106,55,89,88,211,164,197,208,183,100,243,223,101,12,186,72,32,95,109,
213,48,105,112,13,3,229,4,185,151,131,92,101,79,145,83,83,101,218,219,243,3,202,163,102,216,66,229,204,118,113,13,
58,135,104,88,220,218,233,217,180,157,200,0,14,207,58,18,41,34,215,119,45,252,202,106,51,188,184,9,104,241,190,48,
29,192,221,25,148,35,175,105,176,208,198,139,57,164,184,246,155,5,169,221,156,216,40,69,90,75,95,87,234,102,109,67,
128,1,182,99,120,120,141,2,255,0,180,172,28,17,202,142,42,74,201,106,92,201,127,229,151,108,151,181,154,195,221,123,
125,75,23,19,108,106,223,98,94,239,113,157,133,215,1,173,118,163,201,174,227,244,45,114,183,9,203,166,221,237,20,239,
204,255,0,75,155,113,10,198,62,224,185,135,186,97,113,230,90,101,160,215,232,118,116,86,42,14,251,63,220,174,116,233,
234,103,96,107,230,104,120,7,227,61,151,31,56,46,36,233,197,234,143,239,212,122,12,54,50,180,45,42,170,252,237,95,
239,35,211,97,216,164,82,195,212,212,198,95,17,218,223,28,15,33,31,82,234,171,225,229,23,165,23,175,168,247,185,94,
113,78,172,60,21,104,222,62,210,245,53,238,100,215,96,145,117,125,125,35,181,71,196,91,114,223,34,81,197,202,250,51,
218,76,195,115,244,180,124,46,25,222,62,239,211,180,243,184,141,51,165,140,76,26,53,48,89,219,124,97,254,203,179,161,
83,69,232,158,43,53,193,186,145,85,82,214,181,62,117,250,123,186,14,21,93,22,160,94,225,103,91,227,143,219,237,93,
133,42,214,212,143,31,142,203,244,188,233,109,227,239,239,57,79,97,142,66,211,196,118,46,98,119,87,60,237,74,110,156,
180,94,209,27,237,179,175,230,70,133,58,150,212,204,253,87,89,25,60,91,221,189,188,252,150,189,43,51,150,168,233,198,
251,87,239,168,214,146,19,28,214,117,251,143,104,91,99,59,163,175,171,135,116,231,102,86,70,139,7,52,11,218,196,17,
199,189,101,23,192,205,117,97,125,113,48,147,176,28,124,171,35,142,217,22,223,185,83,27,23,105,32,242,88,180,109,132,
172,102,100,156,91,107,142,98,215,88,184,240,156,152,85,224,123,12,83,83,245,222,57,112,212,120,62,251,59,203,223,222,
178,132,244,117,28,122,248,95,13,231,183,175,143,143,167,159,159,172,209,123,28,199,22,184,16,71,16,87,33,59,157,68,
224,224,218,146,214,84,141,174,169,131,68,20,49,104,132,37,130,11,11,115,66,11,89,81,97,220,169,8,230,128,32,33,
8,79,4,7,175,203,143,143,19,203,213,88,60,207,1,209,141,76,191,38,147,199,204,235,31,58,233,113,201,208,173,26,
241,225,253,246,163,233,219,149,156,51,76,178,190,85,85,235,138,186,232,111,111,251,101,103,208,206,28,205,124,114,62,41,
70,153,24,226,215,55,176,133,220,66,106,113,82,142,198,124,223,17,66,120,122,178,163,81,90,81,118,126,163,11,138,166,
146,158,116,5,111,101,64,46,221,0,186,2,73,64,69,208,11,247,161,46,47,222,130,226,253,232,46,47,222,130,226,253,
232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,
130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,
46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,
226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,
47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,253,232,46,47,222,130,226,
253,232,46,47,222,130,226,253,232,46,65,59,33,76,72,9,10,3,214,101,74,102,82,211,84,99,53,99,68,109,97,107,
73,249,35,227,31,168,46,155,51,168,234,74,52,33,183,247,110,243,233,155,135,193,195,9,74,174,107,137,213,20,154,93,
11,233,63,94,168,174,115,203,215,85,201,93,136,77,87,47,198,149,229,231,187,185,118,180,105,170,80,80,92,7,128,204,
113,179,198,226,106,98,106,109,155,111,244,245,108,53,214,211,132,79,161,1,60,212,41,28,213,3,146,2,84,40,66,160,
161,75,1,186,22,197,128,82,230,105,23,138,23,203,43,99,141,133,239,113,176,104,27,149,140,166,162,174,205,212,168,78,
172,212,32,174,222,196,119,105,168,153,70,210,73,14,151,155,193,217,189,192,254,223,66,235,234,85,117,58,63,127,187,30,
191,7,128,134,13,54,245,207,133,241,115,39,239,125,69,95,32,3,76,66,221,227,246,123,85,81,225,102,53,42,36,173,
79,247,209,222,106,184,155,90,247,178,218,142,190,109,245,0,57,125,40,69,30,2,4,101,196,0,55,61,165,93,43,17,
82,109,164,140,193,177,196,72,36,61,195,109,184,127,186,194,237,156,173,24,82,109,61,111,179,245,27,189,54,19,92,199,
85,125,128,242,38,144,240,55,216,141,184,232,95,19,93,36,205,210,90,69,154,70,254,117,166,85,148,181,68,236,169,101,
211,164,156,234,171,53,193,223,220,109,83,210,62,166,80,219,113,59,149,166,117,84,17,217,97,112,82,196,205,35,216,97,
153,111,88,18,84,94,56,185,55,153,31,177,116,120,140,125,181,71,91,62,163,148,110,75,77,41,214,243,99,192,184,127,
78,157,167,75,16,197,35,195,160,20,148,97,140,211,177,34,198,221,192,118,247,149,198,161,134,117,158,156,206,243,53,206,
41,229,212,252,91,10,146,183,70,174,100,184,249,217,227,106,170,103,171,157,197,141,50,187,141,221,227,91,234,1,119,148,
233,198,154,87,212,124,179,25,140,173,139,168,220,22,147,231,215,220,145,163,80,201,12,69,245,19,106,7,139,99,32,255,
0,176,250,87,34,155,87,180,81,212,98,169,212,112,115,173,59,243,39,251,75,180,231,184,2,78,150,216,94,246,46,189,
151,33,115,157,44,162,155,243,86,174,155,152,222,207,24,238,73,239,109,214,105,154,42,83,215,250,24,136,177,220,253,11,
59,156,119,27,109,40,92,64,182,214,85,35,84,164,210,183,1,91,220,109,232,89,26,239,116,0,216,23,52,216,240,36,
41,208,84,181,121,200,117,99,73,33,215,250,21,185,29,37,107,166,98,124,99,81,185,35,184,141,214,74,71,30,116,213,
221,204,69,189,139,59,156,103,14,34,182,84,193,162,46,85,35,108,115,64,174,74,20,179,98,123,183,62,40,237,118,203,
23,36,140,225,66,82,215,177,115,151,12,107,44,62,49,230,86,55,108,221,161,24,115,139,184,139,94,224,158,10,146,242,
122,184,6,146,54,82,229,81,182,162,225,151,27,234,242,217,75,155,60,29,214,187,147,166,219,52,158,28,148,185,158,141,
181,34,90,222,228,108,202,49,51,197,17,115,133,133,207,96,11,92,165,99,149,74,131,147,217,172,222,135,15,157,205,18,
189,161,177,131,248,91,234,238,11,143,58,241,90,150,211,183,195,229,117,164,149,73,43,71,159,135,221,240,58,112,72,200,
108,216,216,27,115,191,86,116,126,175,181,113,39,23,45,111,191,223,220,122,28,53,88,80,243,96,173,209,230,254,29,127,
121,151,20,147,204,73,142,10,135,115,176,140,149,60,44,99,181,174,179,98,192,213,170,219,132,36,255,0,218,217,158,26,
42,230,220,196,100,97,236,7,73,243,139,173,114,171,77,237,57,116,48,24,184,221,211,186,125,54,126,181,115,98,40,241,
8,229,214,250,99,33,28,92,97,223,210,213,170,82,166,213,147,237,239,57,180,41,227,105,207,74,84,244,173,195,163,175,
174,54,103,114,139,24,116,45,13,150,23,241,221,186,175,244,29,215,95,87,10,165,174,44,245,216,12,246,84,149,170,65,
245,247,235,58,46,162,166,174,140,85,82,144,210,238,68,108,79,97,28,138,226,170,178,164,244,38,119,211,203,232,99,96,
177,24,103,102,250,159,74,224,103,149,197,232,103,163,169,115,12,78,12,126,224,1,123,119,95,177,119,24,106,209,169,27,
223,90,62,117,158,101,245,176,117,92,116,124,215,179,155,155,163,224,112,103,161,138,80,64,33,167,251,60,189,139,177,133,
103,19,198,98,114,218,117,121,159,55,239,81,165,45,4,145,19,182,177,107,221,163,127,66,228,70,178,145,212,214,203,42,
82,124,107,155,184,196,199,58,7,221,174,176,237,5,100,214,146,214,104,167,55,66,87,76,203,40,101,76,99,87,139,97,
177,3,135,254,251,22,49,188,30,163,125,101,28,76,86,150,171,126,255,0,104,211,116,46,141,218,93,123,241,4,110,15,
145,110,83,76,235,39,135,149,55,103,250,24,221,13,247,110,231,232,43,53,62,51,76,232,95,92,76,101,135,80,0,92,
246,44,180,141,14,155,110,200,141,36,111,125,138,92,199,70,218,201,252,43,121,144,171,105,153,142,177,222,253,151,88,52,
114,169,206,219,69,69,51,37,102,146,109,32,30,41,225,230,61,221,234,66,163,139,191,0,197,97,35,85,91,100,184,59,
159,55,19,248,28,233,90,230,61,204,115,116,184,27,17,216,185,81,105,171,163,163,173,23,9,56,201,89,163,18,204,227,
180,69,144,150,8,64,132,33,82,4,2,200,66,21,3,130,132,10,131,111,13,175,147,14,196,226,171,139,114,195,187,121,
57,167,136,62,80,180,226,40,170,208,112,103,101,148,230,85,50,236,84,49,52,248,54,174,52,246,167,210,143,73,142,82,
67,89,76,220,99,14,61,100,110,109,223,218,91,219,229,28,10,235,48,53,165,74,94,2,174,175,223,199,128,246,219,170,
202,233,99,232,172,215,3,231,38,174,248,218,227,233,142,201,117,158,108,158,197,220,31,55,40,78,234,130,164,160,23,221,
1,23,64,46,128,93,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,
64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,64,16,
4,1,0,64,16,4,1,0,64,65,59,32,41,196,160,58,56,54,23,46,43,137,54,6,93,177,143,26,89,62,67,125,
189,139,139,138,196,170,16,210,123,120,14,243,32,201,106,102,216,165,70,58,162,181,201,241,46,247,177,46,51,183,155,113,
40,33,134,60,14,130,205,142,32,58,208,222,2,220,25,230,226,123,215,95,150,80,148,155,196,84,218,246,119,247,30,191,
118,249,173,26,48,134,79,131,213,24,91,74,220,219,35,234,218,249,250,15,34,187,163,230,132,242,66,139,108,160,10,130,
66,133,28,16,5,10,137,226,133,177,32,33,146,68,128,163,50,72,201,28,110,146,70,177,141,46,115,141,128,28,73,88,
201,164,174,205,180,169,74,164,148,34,174,222,164,143,71,75,72,204,62,3,174,198,103,11,57,205,227,249,160,246,118,158,
107,171,169,85,213,122,182,126,245,158,239,5,129,142,95,79,207,215,55,181,175,114,230,227,124,59,22,163,28,239,47,59,
0,208,14,192,112,255,0,114,179,130,177,163,17,81,205,234,86,95,190,182,107,56,27,216,133,181,28,25,166,221,136,107,
9,55,183,251,35,100,141,54,217,148,66,71,197,27,95,98,66,199,75,140,228,42,13,125,21,168,177,133,192,91,73,237,
177,230,177,210,51,116,26,213,98,69,59,156,207,21,182,60,205,175,233,191,4,211,73,235,50,88,105,74,62,106,233,253,
189,134,120,112,249,94,251,13,38,220,72,59,15,42,215,58,233,35,151,135,203,42,206,86,86,238,233,59,20,84,66,57,
90,246,139,57,166,247,118,215,61,171,131,90,181,213,153,234,50,236,185,83,146,148,86,181,199,239,253,14,213,30,1,45,
117,180,176,105,190,239,35,111,45,249,174,13,92,106,164,122,172,14,230,167,141,216,181,113,189,157,124,39,102,60,42,139,
7,103,90,0,146,81,193,206,179,109,228,190,193,112,94,38,166,33,219,98,61,93,44,151,9,148,71,194,91,74,92,110,
203,170,250,151,73,169,93,142,195,3,58,179,136,81,195,35,184,253,246,229,131,205,125,214,234,88,41,73,223,65,181,208,
117,153,142,233,105,80,143,131,120,136,70,79,111,157,118,186,175,175,220,121,106,204,75,12,105,112,109,104,145,215,226,200,
158,235,249,205,151,111,75,15,85,237,141,189,104,249,222,63,55,203,226,222,141,107,190,104,201,223,214,236,115,159,138,225,
253,102,210,212,56,115,251,214,255,0,90,228,172,53,75,108,93,127,161,210,84,206,240,90,90,165,39,254,223,254,69,37,
174,160,177,46,154,86,158,87,135,135,161,203,40,209,169,192,187,127,67,85,108,203,5,182,83,107,253,189,210,102,22,84,
209,60,144,218,248,135,63,190,53,204,250,194,205,211,168,182,197,250,172,206,37,60,102,18,110,202,186,255,0,114,148,125,
233,174,210,238,165,116,182,49,22,75,113,123,70,230,188,250,1,186,138,162,142,221,70,217,96,229,87,251,187,75,161,167,
216,157,204,47,165,123,77,156,210,211,242,72,178,206,53,19,216,113,106,224,229,23,105,43,62,39,250,152,205,57,104,190,
147,97,205,100,167,115,76,176,206,58,237,251,247,24,76,109,109,200,7,202,182,93,179,139,42,105,107,70,50,13,238,86,
70,137,39,114,5,218,46,9,23,236,42,237,49,87,142,180,195,136,123,181,60,186,252,200,220,168,181,108,44,154,155,188,
251,217,67,28,100,237,48,243,180,133,150,147,226,53,58,80,123,39,216,255,0,83,30,142,122,129,250,22,87,56,254,15,
134,229,75,123,129,89,92,193,192,174,145,125,194,183,48,209,92,37,219,3,158,221,64,62,221,205,43,23,52,181,27,97,
134,148,213,210,125,76,187,156,94,73,115,137,60,201,42,37,109,134,217,205,203,91,122,200,35,128,67,22,128,218,252,208,
43,34,224,158,91,44,90,54,197,190,3,43,99,36,223,137,244,172,28,142,84,105,54,255,0,111,244,47,213,92,155,221,
221,202,105,27,60,13,223,25,191,30,30,224,60,118,233,60,109,190,203,143,42,252,71,113,75,43,105,121,234,198,244,52,
29,84,30,17,46,136,169,199,25,38,118,134,31,111,144,92,174,60,171,105,61,24,235,124,218,223,239,168,237,168,229,222,
6,30,26,173,163,77,112,201,232,199,245,232,87,102,189,70,53,135,196,247,117,80,201,88,255,0,148,239,189,71,230,31,
24,143,66,217,12,37,73,47,57,232,174,183,221,239,56,152,157,208,224,169,73,248,56,58,175,141,249,177,245,125,102,189,
147,70,92,199,137,188,129,4,172,164,3,128,166,96,97,249,220,79,165,114,35,128,164,190,146,210,233,215,250,29,61,109,
214,99,229,170,140,149,53,252,137,71,183,92,159,89,207,154,178,122,135,234,169,168,154,98,57,201,35,157,111,73,92,152,
210,140,53,69,37,234,58,76,70,62,182,34,90,85,234,74,79,158,77,251,217,13,146,45,188,70,31,43,81,197,136,86,
167,196,186,141,136,159,165,218,161,115,155,109,252,82,69,188,225,107,146,190,169,28,202,21,52,94,149,38,215,67,238,59,
20,216,230,37,8,1,149,243,56,114,18,59,88,255,0,53,215,10,166,14,148,182,197,123,189,199,167,194,110,143,31,69,
90,53,228,215,59,210,95,122,231,119,14,206,53,20,242,3,61,60,18,48,236,254,173,186,29,111,54,223,66,235,171,229,
113,154,243,91,79,172,246,57,86,239,43,97,231,122,212,227,40,189,182,90,47,179,205,236,61,27,49,172,46,186,33,29,
91,30,33,144,93,175,35,83,72,237,184,220,31,169,117,143,9,90,147,188,54,163,221,67,116,57,118,54,10,24,148,244,
37,173,61,171,166,235,90,107,162,233,156,250,236,38,50,211,81,66,246,86,66,7,22,16,231,52,119,128,185,20,113,78,
250,53,60,214,116,153,142,71,77,197,214,194,53,86,28,218,218,233,75,222,112,252,17,174,113,12,147,65,27,246,21,216,
120,91,45,104,242,47,2,164,237,9,91,176,211,168,160,210,219,185,128,2,56,183,112,86,250,117,175,176,235,49,121,102,
138,188,163,213,173,63,223,97,206,117,27,163,118,168,248,14,33,220,66,229,42,169,234,103,67,60,12,169,189,40,108,33,
172,215,102,189,151,238,40,221,181,162,70,10,118,140,209,15,162,144,27,176,107,237,183,31,66,170,178,225,212,73,229,245,
22,184,235,247,152,250,144,93,103,180,159,237,55,136,89,105,241,28,127,23,77,249,203,171,105,89,105,117,69,247,177,119,
95,227,19,111,53,185,43,26,154,245,152,86,193,233,71,204,87,124,127,167,1,168,24,117,233,112,32,131,98,10,221,165,
171,81,214,170,111,74,207,106,47,107,11,113,178,134,212,172,102,140,120,186,77,173,109,129,220,127,178,215,46,51,151,75,
102,139,217,251,234,245,106,227,49,213,209,245,228,232,22,149,162,205,0,124,97,216,123,251,22,84,170,232,237,216,104,199,
96,60,59,243,87,156,182,115,243,62,126,46,174,35,153,213,27,109,107,246,115,92,189,35,207,248,25,61,133,8,34,224,
172,174,106,113,182,166,86,220,149,48,104,139,110,132,176,66,5,76,72,64,21,4,115,66,16,132,8,14,214,3,140,251,
221,80,97,168,187,169,36,62,48,27,150,31,148,7,214,57,133,193,198,225,124,52,116,163,244,151,238,199,170,220,214,127,
228,234,158,10,190,186,82,219,204,249,75,226,184,87,58,70,230,49,131,117,87,173,160,1,244,238,26,203,89,184,104,63,
132,222,214,253,75,86,19,25,127,225,212,219,251,219,206,115,183,69,185,191,7,253,179,2,175,77,235,105,112,46,53,199,
23,216,112,157,194,235,178,60,57,67,186,160,115,80,16,168,35,116,2,232,5,207,122,1,115,222,128,92,247,160,23,61,
232,5,207,122,1,115,222,128,92,247,160,23,61,232,5,207,122,1,115,222,128,92,247,160,23,61,232,5,207,122,1,115,
222,128,92,247,160,23,61,232,5,202,1,115,222,128,92,247,160,23,61,232,5,207,122,1,115,222,128,92,247,160,23,61,
232,5,207,122,1,115,222,128,92,247,160,23,61,232,5,207,122,1,115,222,128,92,247,160,23,61,232,5,207,122,1,115,
222,128,92,247,160,23,61,232,5,207,122,1,115,222,128,92,247,160,23,61,232,5,207,122,1,115,222,128,92,247,160,23,
61,232,5,207,122,1,115,222,128,92,247,160,23,61,232,5,207,122,1,115,222,128,92,247,160,23,61,232,5,207,122,2,
9,64,110,225,120,93,86,43,86,32,166,102,195,119,189,223,21,131,180,174,62,35,19,10,17,210,151,254,78,223,39,201,
113,25,173,127,3,135,93,45,236,75,141,252,22,214,122,188,66,182,139,42,225,3,14,195,136,117,107,197,203,143,22,159,
150,238,254,193,203,235,233,104,82,169,142,169,225,106,253,21,251,178,248,179,233,121,166,63,9,185,92,18,192,224,93,235,
203,93,248,87,243,75,159,147,30,13,189,62,25,206,115,222,92,226,92,73,185,36,220,149,232,82,75,82,62,63,57,185,
201,202,78,237,144,169,136,178,20,149,10,18,226,193,11,96,160,36,4,45,137,3,100,50,72,184,5,98,205,137,23,13,
219,125,135,106,198,230,232,195,86,179,209,80,225,194,130,156,75,48,181,83,198,224,255,0,36,211,203,243,136,227,216,59,
202,235,43,87,240,175,70,63,69,118,254,139,180,247,57,102,84,176,20,188,45,85,252,89,47,97,62,15,234,146,219,201,
90,182,182,76,175,241,205,184,145,197,34,181,22,189,75,201,152,72,55,28,187,44,182,92,226,56,178,209,211,186,93,236,
108,54,88,202,162,137,178,150,21,213,215,109,72,217,101,35,90,210,227,171,97,184,28,45,222,86,167,86,250,142,194,24,
21,20,219,253,174,147,98,8,30,241,166,158,7,62,252,152,210,235,250,22,169,205,45,114,103,55,15,135,148,214,141,24,
55,208,155,247,27,44,194,42,207,199,128,198,59,94,224,195,254,98,22,167,138,135,3,191,111,184,231,211,200,177,47,233,
195,71,157,181,31,196,209,183,6,7,214,110,252,67,15,101,182,45,235,131,136,244,45,51,198,91,100,95,81,217,97,183,
55,225,62,149,122,107,155,73,63,119,121,210,101,54,11,74,219,75,136,25,8,181,204,98,255,0,177,113,101,82,188,222,
168,216,239,169,96,242,156,42,181,74,250,86,226,95,167,196,164,249,135,4,195,227,45,164,162,125,68,163,240,164,54,30,
213,148,48,56,138,174,243,149,151,49,175,17,186,156,163,47,139,142,26,139,156,184,229,171,189,246,28,170,172,229,139,200,
92,216,229,109,59,109,179,34,22,183,156,238,185,148,242,170,43,91,87,233,60,222,55,119,217,157,70,227,9,40,46,40,
173,158,183,172,228,212,215,72,246,245,245,114,58,89,15,196,15,37,219,246,239,200,46,101,58,41,121,176,86,71,154,198,
102,51,154,240,216,153,57,75,130,238,250,248,245,240,47,121,198,146,75,56,155,157,205,201,60,215,57,68,242,213,107,89,
182,83,173,185,32,146,60,215,43,45,19,87,134,189,211,102,23,204,219,120,141,222,251,19,201,102,163,198,113,106,98,23,
213,70,34,242,120,155,172,236,113,157,70,246,149,213,99,197,91,24,105,145,112,13,236,47,218,132,186,189,205,248,49,140,
66,6,8,197,65,124,99,110,174,97,214,55,208,238,30,101,199,158,22,148,157,218,215,198,181,123,142,227,13,158,227,168,
71,65,84,210,143,20,188,229,213,43,219,213,99,161,14,49,135,206,52,214,81,190,157,231,110,182,153,197,205,29,229,142,
253,133,113,167,133,169,31,161,43,243,62,245,220,119,116,51,236,21,101,163,139,164,224,249,80,109,174,151,9,124,37,234,
55,91,135,199,85,9,154,146,118,212,70,6,239,136,106,183,231,13,139,124,225,104,117,220,30,140,213,159,63,238,207,212,
118,177,202,225,138,131,171,134,154,156,87,12,117,219,165,106,148,127,220,189,102,156,148,154,7,16,123,193,91,227,86,231,
87,87,3,161,195,115,85,236,112,37,214,255,0,223,122,218,164,142,186,165,38,157,255,0,126,179,3,129,236,178,216,142,
44,211,41,164,19,222,173,205,90,23,96,143,63,149,91,145,196,128,209,248,90,130,54,72,193,112,234,38,237,111,8,197,
251,78,233,107,240,153,105,40,236,143,196,159,9,156,112,145,195,206,154,17,226,47,141,86,91,36,204,142,100,77,34,218,
201,231,115,101,130,147,102,249,83,167,29,151,247,17,97,114,44,0,60,130,183,49,209,90,213,181,11,0,56,15,58,5,
20,140,177,196,231,112,216,118,157,130,194,82,72,228,210,163,41,108,212,184,246,27,177,82,25,26,214,181,142,113,39,98,
118,7,200,56,149,199,149,91,107,103,109,71,2,234,36,162,155,111,247,169,109,103,162,195,176,86,195,11,170,106,156,216,
154,208,110,247,184,1,31,159,133,255,0,246,23,89,95,23,164,244,33,175,226,123,124,171,115,234,133,55,136,196,53,20,
184,91,86,143,175,101,253,219,21,217,203,196,49,170,58,73,58,188,54,31,8,148,11,117,243,183,196,29,237,103,225,121,
93,232,92,202,24,73,205,94,171,178,226,91,125,111,131,213,214,121,236,211,116,56,92,44,180,48,16,211,149,190,148,151,
154,191,166,31,89,243,207,87,242,156,26,170,202,170,201,186,250,185,228,158,75,88,58,67,123,14,193,216,59,130,236,105,
210,133,53,163,5,100,120,220,94,54,190,50,167,134,196,205,206,92,109,223,171,129,46,101,100,105,185,215,91,146,58,185,
206,230,50,226,178,177,165,201,141,69,91,19,78,196,106,178,88,105,151,100,133,164,57,164,180,142,96,172,92,111,180,219,
78,171,139,188,93,153,184,202,177,166,210,71,191,202,105,183,164,112,43,75,165,196,206,206,158,57,53,105,173,124,107,87,
90,216,204,236,154,198,224,130,222,213,173,196,230,83,175,194,158,163,177,135,226,12,141,158,13,80,237,49,60,220,59,250,
183,118,249,59,87,10,189,6,222,156,118,251,207,79,149,230,113,166,188,94,179,180,37,177,242,95,31,67,225,235,50,200,
250,136,42,77,158,232,228,105,184,115,92,65,244,133,174,42,50,143,26,57,53,103,90,133,87,102,227,37,194,155,79,173,
27,15,204,21,37,186,106,225,130,169,173,31,202,179,199,183,231,139,21,173,96,161,245,27,143,70,206,167,168,230,212,221,
62,33,171,98,99,26,137,114,151,157,237,171,75,223,206,90,12,107,9,50,90,122,106,200,216,225,99,165,205,149,190,112,
108,224,164,240,149,173,230,180,223,173,119,163,42,27,161,203,92,191,141,78,113,139,226,113,154,237,81,146,237,55,13,14,
23,48,235,33,198,96,234,200,216,75,27,193,183,152,45,30,22,172,117,74,155,191,51,71,104,242,252,190,178,211,165,139,
142,143,243,70,73,246,38,96,168,195,104,88,225,163,22,161,44,60,53,72,91,110,237,194,217,12,69,71,182,15,168,226,
226,114,140,36,31,153,138,167,110,121,53,239,70,179,169,173,226,178,186,136,233,224,69,83,0,250,74,218,170,95,91,139,
234,103,2,88,75,106,141,122,122,191,234,69,123,217,30,10,101,254,78,25,137,28,96,153,142,250,1,79,9,163,194,215,
74,125,196,241,39,91,100,99,63,233,148,31,98,145,133,248,101,75,60,103,65,48,22,226,90,86,197,136,131,216,209,196,
169,148,98,33,174,80,146,93,15,247,234,49,58,149,147,51,199,96,212,209,96,224,127,111,236,43,37,81,197,234,253,254,
249,141,19,193,70,180,124,229,173,112,254,187,125,77,122,205,41,104,156,14,215,39,145,28,255,0,221,114,35,89,29,69,
108,190,73,234,219,251,237,247,152,76,14,111,151,235,89,233,166,113,158,30,80,253,237,50,176,61,237,23,7,72,27,16,
56,44,91,72,223,8,202,75,94,195,95,16,165,46,140,213,181,155,255,0,41,164,241,254,215,183,210,182,208,169,103,160,
253,93,199,11,52,193,233,71,198,98,181,253,107,126,46,254,179,150,77,199,140,219,247,246,46,81,231,228,238,188,229,114,
134,54,158,14,35,185,101,164,205,78,154,123,25,66,210,5,200,43,43,154,92,26,214,209,91,119,170,96,209,22,67,27,
16,132,10,220,130,202,139,16,161,8,230,169,2,3,179,131,99,243,97,164,65,51,76,244,164,239,25,54,44,239,105,229,
228,224,87,7,21,130,141,111,58,58,165,251,218,122,156,131,116,213,114,223,224,212,90,116,184,184,87,60,95,7,58,216,
248,120,207,65,81,128,225,248,213,27,177,12,14,165,129,223,132,203,88,95,177,205,226,211,223,193,117,212,241,213,112,210,
240,88,133,171,247,179,143,222,123,12,102,229,176,25,229,23,141,202,42,37,46,21,177,95,138,75,108,95,63,209,124,7,
150,171,160,171,161,159,170,171,167,124,46,229,168,108,124,135,129,93,205,42,244,234,171,193,220,249,190,63,42,197,101,245,
60,30,42,155,139,231,216,250,30,198,97,234,205,246,91,110,112,116,25,29,83,175,192,165,201,162,202,150,30,196,184,209,
100,104,61,133,9,102,70,146,169,44,65,4,32,43,186,1,186,1,186,11,17,186,2,119,183,4,3,198,65,97,191,98,
133,177,59,217,46,93,17,186,92,150,27,160,177,6,232,44,46,109,186,162,196,92,161,5,202,1,114,128,93,0,185,64,
46,80,19,114,133,176,221,65,96,46,130,195,116,184,176,221,46,93,17,186,92,154,44,110,151,26,35,116,184,209,99,123,
37,197,134,232,44,55,65,97,186,162,195,123,40,44,55,65,97,186,11,2,74,160,139,161,5,202,0,128,92,160,23,40,
5,202,1,116,2,232,5,208,11,160,23,40,5,202,1,116,2,229,1,55,40,6,232,91,18,26,92,67,90,9,39,128,
3,138,151,177,146,131,147,178,218,122,60,39,40,214,214,56,77,94,13,37,61,174,117,108,242,60,135,135,148,174,175,19,
154,66,159,155,79,206,125,159,190,131,221,100,123,133,197,99,26,171,140,254,21,61,186,254,147,93,15,98,231,125,71,67,
16,204,88,126,15,68,112,220,191,27,11,135,25,134,237,105,237,7,240,157,223,193,113,168,96,106,226,37,225,113,47,213,
251,216,142,239,52,221,86,7,39,161,226,25,36,85,215,214,218,147,227,79,235,75,157,234,92,23,60,100,146,73,52,174,
150,87,185,239,113,185,115,141,201,61,235,188,140,84,85,145,242,186,181,103,86,110,165,71,118,245,182,246,178,139,35,89,
33,1,42,25,88,40,80,133,38,200,9,176,67,43,18,27,117,46,100,163,114,225,170,92,216,162,101,100,100,172,28,142,
69,58,87,61,30,11,134,8,99,110,37,83,30,167,241,167,141,194,227,111,229,8,236,28,187,78,252,151,87,139,196,105,
63,5,7,211,221,222,123,157,207,228,234,148,86,59,17,27,191,168,159,55,215,107,137,125,85,194,245,236,70,89,223,169,
230,206,46,115,141,203,137,237,253,189,235,8,43,35,151,137,158,148,157,157,219,253,245,190,22,81,148,186,172,79,3,217,
196,158,229,147,169,99,76,48,122,90,217,149,148,141,150,80,208,210,235,31,24,141,252,203,7,85,197,92,228,211,192,170,
178,209,74,246,219,111,222,206,115,97,243,81,82,93,174,120,121,181,192,138,206,183,159,135,214,181,40,84,169,173,118,254,
238,115,106,98,48,152,75,198,78,239,249,108,251,126,138,237,53,231,197,192,254,15,79,20,87,22,213,32,235,94,123,247,
216,121,130,219,12,47,41,223,177,28,44,70,123,111,238,105,168,243,191,62,93,58,245,47,82,57,243,98,181,178,237,45,
109,67,219,204,25,8,30,129,178,228,199,13,78,59,34,186,142,150,190,117,139,171,170,165,105,53,253,78,221,75,81,134,
43,212,75,102,129,126,36,218,235,57,121,139,89,196,162,188,98,118,75,89,216,109,84,116,80,54,50,210,221,174,1,216,
158,251,113,62,85,194,116,221,71,115,211,195,27,79,5,77,66,214,247,245,109,125,46,220,198,165,78,40,249,154,24,208,
90,60,187,173,212,240,234,58,217,215,226,243,153,87,90,49,212,141,19,46,254,38,219,250,87,35,71,140,233,252,55,36,
203,166,205,116,143,117,154,205,255,0,247,222,177,191,2,57,26,22,78,115,122,151,239,172,208,146,119,73,41,121,218,251,
1,216,59,23,34,48,73,88,233,106,226,101,82,110,111,255,0,8,199,112,235,220,158,235,113,186,203,97,165,181,45,166,
23,191,123,13,187,150,196,142,45,74,156,8,199,117,145,163,72,169,119,98,88,197,200,139,171,99,27,147,125,148,50,185,
40,82,80,201,51,60,19,212,83,204,217,169,229,146,41,91,193,236,113,105,30,112,181,206,17,154,209,146,186,57,120,108,
69,108,60,213,90,50,113,146,225,78,207,173,29,202,108,118,42,135,53,152,204,1,199,157,85,56,13,148,119,144,54,119,
208,123,215,95,83,6,226,175,65,250,158,206,244,122,236,30,233,41,215,106,25,172,47,252,240,213,63,90,250,50,236,124,
231,90,108,42,141,244,77,172,160,174,240,152,15,25,25,31,197,61,142,222,224,247,16,184,112,196,205,75,66,164,108,250,
125,199,165,175,146,225,103,65,98,176,117,188,37,55,194,163,179,154,90,238,159,51,71,26,90,48,36,176,123,77,251,1,
250,71,21,205,141,93,91,15,45,95,0,148,181,59,245,246,173,166,3,78,214,141,236,123,109,251,10,216,170,54,113,30,
21,71,111,239,214,83,67,64,184,97,36,113,187,150,87,124,102,151,78,43,100,117,240,235,32,200,91,98,198,53,150,236,
30,213,109,125,164,117,92,117,193,37,251,231,48,189,238,115,238,226,73,89,164,146,212,113,170,78,82,119,144,13,111,201,
41,118,99,162,184,139,233,182,219,125,106,92,219,163,98,90,208,231,110,235,119,158,106,55,99,40,197,73,235,102,104,162,
107,158,26,9,39,157,155,115,230,11,92,164,210,185,203,161,66,50,146,75,221,115,167,73,68,94,241,161,164,187,183,159,
164,221,113,106,213,178,214,122,12,14,94,234,73,104,173,127,190,23,126,195,180,231,208,96,3,94,32,117,212,145,118,210,
48,248,199,176,189,223,130,59,184,158,197,193,81,169,139,213,79,232,241,247,46,19,212,202,174,11,32,90,120,205,117,94,
181,77,109,233,156,182,197,115,109,124,71,157,197,113,218,172,78,80,233,164,104,99,126,36,49,237,27,60,131,183,188,238,
187,44,54,14,20,85,162,189,124,44,240,249,214,232,241,25,156,244,170,201,89,108,138,213,24,244,46,62,119,118,113,164,
144,185,215,38,253,235,157,24,216,242,245,106,185,59,178,164,237,193,83,91,119,40,240,72,189,182,242,44,145,166,162,111,
89,137,102,113,217,23,183,36,35,118,43,205,83,6,72,216,93,10,182,92,176,60,148,102,113,145,145,146,57,142,187,77,
150,13,38,142,69,58,174,14,233,155,145,189,178,71,182,214,226,57,127,250,150,153,45,22,118,148,170,42,145,213,171,247,
238,59,244,18,154,234,111,2,113,253,211,24,188,87,226,240,63,7,203,216,186,234,209,240,114,240,139,232,189,188,220,231,
178,203,107,60,109,47,20,151,247,177,94,111,243,37,245,122,109,179,140,212,149,142,120,216,29,87,216,14,54,255,0,101,
186,46,199,91,90,155,158,205,191,191,113,168,224,230,155,143,255,0,90,220,181,157,108,148,162,238,139,67,86,232,201,45,
115,135,117,212,149,52,246,153,208,198,202,155,188,91,70,225,169,108,160,216,0,238,4,114,62,80,180,248,55,19,179,120,
216,213,90,150,190,30,47,89,161,81,17,109,203,119,104,226,211,197,171,124,37,125,167,79,137,162,227,119,29,156,92,40,
214,112,223,113,233,11,114,103,2,81,215,173,27,52,181,147,210,184,58,25,229,140,255,0,97,229,191,82,213,82,148,103,
244,149,206,126,15,29,91,10,211,165,55,30,134,215,185,157,54,99,181,78,103,223,228,101,77,142,253,123,3,207,206,216,
253,43,137,44,28,19,243,85,186,59,182,29,253,61,210,98,101,31,227,73,84,254,164,155,235,213,46,211,59,113,10,26,
146,12,144,62,157,215,248,209,59,172,104,62,67,184,244,149,131,161,82,27,29,250,117,126,157,135,38,25,158,19,17,103,
56,56,62,56,189,37,212,237,37,237,51,44,148,140,156,23,211,190,41,197,174,68,103,127,46,147,98,61,11,92,106,56,
234,146,183,79,126,195,151,87,3,26,233,202,131,83,254,157,190,203,180,151,81,167,212,58,55,147,99,183,29,184,121,86,
253,52,209,214,120,180,160,239,98,193,165,158,53,172,56,112,191,152,133,54,153,40,184,107,253,250,206,53,117,1,129,250,
216,219,66,227,177,191,197,61,158,197,206,163,91,73,89,237,60,182,99,150,120,9,105,193,121,143,177,241,116,113,117,28,
249,34,124,110,179,133,143,27,46,76,100,158,195,165,171,70,84,221,164,83,81,225,101,149,141,90,79,132,171,180,56,109,
177,69,116,96,212,100,84,180,1,218,173,204,28,44,138,16,178,53,52,16,150,33,8,14,234,220,150,34,202,146,195,154,
2,16,134,122,90,202,170,42,129,61,36,242,67,32,224,230,27,31,247,11,93,74,80,171,29,25,171,163,151,131,199,226,
48,85,21,108,52,220,100,184,83,183,237,115,30,187,13,207,49,62,47,6,199,176,246,84,70,118,115,227,104,223,202,195,
177,243,89,116,184,140,157,167,165,135,149,159,239,132,250,110,83,190,53,57,195,192,103,52,20,226,246,180,151,108,94,167,
234,104,235,199,132,100,124,108,107,195,113,38,209,202,69,250,176,253,54,253,7,254,194,184,143,23,152,97,117,85,134,146,
235,237,71,162,142,231,119,29,158,249,216,28,66,165,55,193,125,31,187,63,131,43,55,71,53,219,154,92,66,154,86,242,
235,24,230,31,72,184,89,195,116,52,254,188,26,237,56,152,141,231,49,107,94,23,19,25,47,230,77,118,171,163,73,221,
31,227,192,218,212,71,201,63,255,0,242,185,11,61,195,115,245,29,60,183,167,206,215,163,246,255,0,66,7,71,216,233,
229,69,235,255,0,217,60,189,134,231,234,253,66,222,155,59,124,52,253,191,208,30,143,49,222,202,47,95,254,201,229,236,
55,63,80,249,165,206,248,233,251,127,161,134,78,143,113,208,111,251,139,215,255,0,178,201,103,152,119,199,212,106,158,245,
57,212,118,186,126,223,232,83,224,251,29,119,42,47,95,254,202,249,115,14,184,250,140,86,245,121,211,244,126,223,232,75,
122,58,199,137,220,209,15,44,255,0,236,177,121,238,27,159,168,206,59,212,103,79,134,159,183,250,22,248,57,199,121,201,
65,235,207,217,79,46,225,248,159,87,234,101,243,79,156,173,178,167,237,255,0,241,42,122,58,198,193,253,242,131,215,255,
0,178,121,119,15,196,250,191,83,23,189,78,113,202,167,237,255,0,241,42,122,61,198,219,252,165,7,175,255,0,101,86,
121,135,124,15,171,245,48,150,245,153,196,126,181,63,111,255,0,137,95,184,28,103,250,202,15,94,125,139,47,45,97,248,
159,87,234,107,249,177,205,151,214,167,237,191,202,84,228,76,100,113,150,135,215,159,98,44,230,135,19,234,253,76,101,189,
158,106,190,181,63,111,255,0,137,136,228,188,96,109,106,83,228,151,253,150,107,54,161,207,212,113,229,189,238,107,29,94,
103,181,250,20,57,59,25,249,20,222,183,253,150,94,85,161,207,212,106,123,129,205,87,4,125,175,208,175,220,126,49,127,
137,79,235,66,190,84,161,198,250,140,62,65,230,188,152,251,69,134,78,198,8,248,180,222,183,253,148,242,173,14,126,163,
47,144,57,175,20,125,175,208,131,147,113,142,202,97,254,47,251,43,229,90,28,253,70,47,112,57,175,20,125,175,208,175,
220,110,47,255,0,77,235,127,217,60,171,67,159,168,199,228,14,105,252,190,215,232,62,227,113,139,112,167,245,191,236,158,
85,161,207,212,30,224,115,94,40,251,95,160,251,141,198,15,226,222,183,253,147,202,180,57,250,138,183,1,154,62,71,181,
250,18,50,94,50,127,22,245,191,236,158,86,161,207,212,100,183,190,205,94,205,15,107,244,46,220,143,141,59,129,164,245,
223,236,177,121,197,14,126,163,108,119,185,205,158,205,15,107,244,50,55,32,227,174,225,224,126,191,253,150,47,58,195,174,
62,163,124,119,178,206,37,179,67,219,253,12,205,232,231,48,56,108,104,127,241,31,236,176,121,238,27,159,168,228,71,122,
156,238,91,60,31,183,250,27,17,116,99,152,100,63,190,97,205,252,234,139,126,197,131,207,176,220,253,70,248,239,77,157,
240,232,123,95,161,210,166,232,107,52,212,143,189,84,96,255,0,165,92,198,253,118,83,203,216,126,127,223,172,198,91,214,
230,208,94,115,143,222,126,232,155,109,232,43,57,185,214,19,96,102,255,0,255,0,82,139,218,175,151,40,113,62,206,243,
83,222,215,50,91,101,30,169,254,67,59,58,0,207,15,225,46,5,255,0,247,72,71,250,149,242,221,23,192,251,59,200,
247,186,199,45,179,143,179,83,242,7,123,159,243,179,15,141,62,2,63,255,0,105,15,218,83,203,116,120,159,103,120,91,
220,227,158,201,47,102,167,228,49,187,160,92,230,63,151,192,252,216,148,94,213,124,183,71,137,246,119,151,230,219,48,123,
37,30,169,254,67,19,250,12,206,44,23,51,96,167,201,136,196,127,106,158,92,161,196,251,59,204,150,246,121,147,217,40,
245,79,242,154,207,232,99,54,51,140,152,79,254,57,135,246,167,151,40,115,246,119,153,45,235,243,87,177,199,239,126,83,
11,250,35,204,204,30,52,216,87,254,49,165,79,47,97,249,250,140,214,245,89,187,216,225,214,255,0,41,174,238,139,115,
11,127,150,195,79,146,162,255,0,177,95,47,97,185,250,140,254,105,51,167,195,15,105,247,24,143,70,89,128,127,43,135,
250,243,236,79,47,225,185,250,191,82,124,209,231,124,116,253,167,249,72,61,26,102,14,82,208,122,243,246,83,203,248,110,
126,175,212,61,232,243,190,58,126,223,255,0,18,62,13,51,7,57,112,255,0,94,126,202,121,127,13,207,213,250,147,230,
143,60,227,167,237,191,202,65,232,219,31,3,247,220,63,215,159,178,175,151,176,220,79,171,245,35,222,147,59,95,90,159,
182,255,0,41,79,131,124,127,250,202,15,94,125,138,249,123,13,207,213,250,152,124,211,103,92,116,253,191,254,37,79,71,
152,224,54,235,104,61,113,246,43,229,204,63,19,234,253,77,111,122,188,225,125,106,126,223,255,0,18,167,163,236,112,31,
223,40,79,146,99,236,87,203,120,126,126,175,212,214,247,174,206,23,214,167,237,254,133,78,64,199,71,7,81,250,239,246,
85,103,88,126,126,163,7,189,134,113,199,15,111,244,43,247,3,142,246,210,31,241,191,217,95,45,97,249,250,140,94,246,
89,199,242,123,95,161,83,144,241,214,254,41,235,191,217,95,44,225,249,250,140,30,246,153,194,228,123,95,161,83,145,241,
193,202,151,214,255,0,178,203,203,24,126,126,163,83,222,231,55,92,143,107,244,35,238,35,27,255,0,165,245,191,236,158,
87,161,207,212,98,247,186,205,191,147,218,253,7,220,70,53,255,0,75,235,127,217,60,175,67,159,168,124,221,230,223,201,
237,126,131,238,35,26,191,243,95,91,254,201,229,122,28,253,67,230,235,54,254,79,107,244,39,238,27,27,255,0,165,245,
223,236,158,88,195,243,245,25,124,220,102,239,145,237,126,131,238,27,28,236,165,245,201,229,140,63,63,80,249,184,205,255,
0,147,218,253,7,220,54,57,111,230,190,185,60,177,135,231,234,47,205,198,111,252,158,215,232,62,225,241,191,250,95,91,
254,201,229,140,63,63,81,62,110,115,111,228,246,191,66,167,36,227,67,241,95,91,254,202,249,94,135,63,81,139,222,239,
54,92,143,107,244,51,67,145,49,87,159,190,212,82,198,59,67,156,227,244,5,174,121,205,21,177,54,114,176,251,218,230,
51,127,196,169,8,174,150,253,200,221,110,78,194,232,64,126,43,139,6,128,47,96,68,96,250,110,79,161,104,121,173,106,
186,168,195,226,118,177,220,22,93,129,90,121,150,42,203,139,84,125,247,111,212,137,56,238,90,193,1,110,17,68,42,38,
27,117,128,91,252,238,223,208,17,96,177,120,157,117,229,101,251,224,90,132,183,73,144,100,183,142,89,71,78,124,127,252,
165,175,169,35,206,226,185,135,17,197,156,91,52,189,92,55,184,134,61,155,231,230,124,235,179,195,96,105,80,215,21,175,
140,241,25,214,234,113,217,171,113,171,43,67,146,181,47,95,11,245,156,158,107,152,121,178,121,32,30,100,4,169,115,43,
5,11,98,80,200,148,4,129,220,161,146,69,131,123,84,185,177,64,184,28,172,163,102,200,163,43,33,46,177,182,203,7,
43,28,170,116,28,181,158,131,5,194,25,83,170,170,165,167,193,34,248,199,250,199,114,96,253,171,173,197,226,156,60,200,
253,39,217,206,123,61,207,228,81,197,105,98,43,175,225,67,111,243,62,8,175,139,58,147,189,243,72,226,64,185,22,13,
27,0,56,91,200,23,14,9,69,30,143,19,57,86,147,213,234,224,232,232,91,17,72,168,156,243,96,11,137,219,97,186,
202,85,172,105,163,151,57,106,90,219,50,202,105,169,91,119,222,73,1,182,136,206,222,66,239,103,165,99,29,41,236,212,
191,124,29,231,34,183,128,194,171,203,206,150,203,45,158,183,249,122,206,93,85,91,222,11,30,240,200,198,221,91,5,154,
60,131,159,148,174,85,58,105,107,91,79,63,140,198,202,119,140,157,162,184,22,165,234,92,47,141,187,156,233,102,223,197,
54,177,216,46,84,97,198,116,85,241,23,126,105,174,94,92,77,201,185,43,109,172,112,156,220,140,145,66,249,101,12,107,
110,79,5,140,164,162,174,205,212,104,74,172,212,34,181,155,178,75,29,20,102,42,98,210,241,198,94,110,61,203,143,24,
186,142,243,234,59,106,181,161,131,139,167,135,105,190,87,27,230,230,226,111,164,231,190,82,231,151,56,146,73,185,230,74,
228,168,240,35,164,157,86,221,229,194,64,113,115,185,219,185,26,176,140,156,153,177,28,103,240,69,220,118,255,0,96,181,
201,241,156,218,84,159,6,223,222,195,29,116,224,59,193,216,110,214,31,26,220,221,236,28,61,43,42,48,250,207,132,209,
152,226,18,126,2,47,84,118,243,190,229,179,173,154,5,228,220,131,111,34,228,164,116,242,157,245,236,5,237,108,63,243,
9,216,246,4,81,109,243,24,202,164,97,15,230,125,139,245,53,239,255,0,235,91,44,112,220,136,185,84,151,28,208,128,
33,81,42,25,34,224,40,102,145,59,40,100,172,77,207,98,134,119,123,9,23,7,112,129,92,220,161,172,168,160,170,21,
20,149,15,130,65,248,76,60,71,97,28,8,238,43,69,106,81,171,29,25,171,163,181,203,179,10,248,10,190,31,13,81,
194,92,107,135,153,173,141,115,59,163,208,195,139,97,88,149,153,88,35,161,168,63,202,0,122,151,158,251,110,207,164,121,
23,91,60,53,106,58,233,249,203,183,245,247,158,219,13,157,229,217,149,161,139,74,141,78,59,63,6,250,109,174,29,177,
232,54,42,240,129,78,27,174,104,154,29,187,126,248,30,8,237,7,152,90,169,98,116,246,35,155,141,200,214,30,218,115,
74,250,214,180,211,92,105,240,174,115,152,250,70,52,186,243,211,128,57,245,173,250,184,174,90,170,223,3,234,58,10,152,
40,70,247,156,125,165,238,218,105,200,216,67,173,215,176,242,58,65,54,250,22,248,185,113,29,93,88,82,78,218,105,244,
39,220,81,158,8,208,75,204,239,60,154,208,26,60,231,117,94,155,217,99,84,60,90,55,115,210,124,202,203,183,95,184,
171,167,143,81,209,16,107,121,2,73,183,157,100,160,248,89,140,241,20,239,230,198,203,214,251,76,254,14,11,190,171,173,
90,103,45,225,83,102,196,84,15,105,6,86,16,15,13,94,47,209,196,173,114,174,158,195,155,71,44,148,95,241,23,94,
174,205,172,234,208,208,49,224,184,150,54,40,247,146,71,27,50,49,253,163,192,121,55,43,135,90,179,90,184,94,206,54,
122,60,187,44,132,239,38,210,132,126,147,122,163,21,206,246,46,141,109,240,35,29,118,99,134,149,166,12,9,164,17,177,
172,123,108,127,65,167,135,148,239,228,89,209,192,202,126,118,35,171,189,252,22,163,141,153,110,166,150,25,58,57,58,215,
233,26,215,254,196,246,127,83,215,196,145,230,30,247,203,35,158,247,189,239,113,185,46,55,36,246,146,187,84,146,86,71,
129,169,82,85,36,229,54,219,123,110,238,223,75,40,91,127,149,232,89,92,212,227,126,62,160,35,127,38,187,208,151,68,
84,165,196,203,55,72,113,215,245,216,168,238,246,25,199,69,63,56,22,177,192,217,228,27,108,29,237,75,180,87,8,77,
59,62,190,243,3,162,112,216,133,154,145,196,157,22,181,51,25,27,88,236,179,52,56,240,50,164,91,110,10,154,237,98,
16,132,143,40,66,166,88,30,245,12,211,50,71,33,99,129,6,196,115,88,201,92,223,74,171,131,186,54,163,168,123,92,
215,2,90,230,155,135,55,145,237,11,76,160,153,216,210,197,73,52,246,53,173,53,239,71,163,214,204,67,15,53,241,128,
37,109,188,37,173,28,29,202,64,59,15,62,245,213,217,210,159,131,123,56,59,143,118,170,67,48,195,60,100,23,158,191,
188,75,129,240,77,46,41,112,243,154,50,190,25,1,15,96,47,183,22,243,242,46,68,84,150,205,135,79,94,116,170,38,
166,181,243,124,13,9,161,123,95,118,29,99,141,199,21,201,140,211,218,116,184,140,60,162,239,29,107,180,194,217,28,199,
92,29,214,109,92,227,70,171,131,185,176,217,203,200,184,6,220,187,60,139,91,133,142,108,49,58,79,95,7,239,87,113,
47,100,111,23,101,131,187,56,15,246,82,45,173,76,202,172,33,61,112,219,217,250,123,141,103,181,205,118,146,44,121,130,
182,166,158,179,129,56,202,47,69,234,33,165,193,195,117,90,36,27,76,216,141,228,58,252,22,185,35,151,74,109,59,155,
208,206,219,104,120,4,95,129,250,199,98,227,202,15,106,59,138,24,152,219,66,74,235,247,179,139,212,118,41,113,17,161,
177,213,51,194,25,248,37,198,207,3,185,227,234,55,11,131,82,134,187,195,83,236,234,61,70,19,53,243,84,43,173,56,
240,95,84,146,230,146,215,234,105,174,99,101,244,112,212,66,233,176,247,25,131,119,124,100,90,70,142,246,243,29,227,232,
90,149,87,7,163,83,87,63,7,95,121,205,150,6,158,34,14,174,13,233,91,108,118,73,46,120,240,174,120,221,116,28,
247,68,219,152,164,99,93,27,133,172,120,91,176,174,74,147,218,182,157,60,232,199,92,38,175,23,251,179,239,224,122,206,
29,109,27,169,164,49,74,11,162,55,49,188,241,29,222,80,185,244,170,233,173,37,183,132,242,56,252,11,195,75,193,212,
215,31,170,254,29,43,245,216,115,95,9,27,143,25,171,150,164,116,21,40,53,173,107,70,18,55,89,220,226,202,37,64,
226,21,49,74,250,136,44,32,240,243,171,115,23,6,138,145,110,74,152,56,144,134,54,33,12,108,16,130,219,108,178,33,
94,8,64,128,32,36,112,221,66,166,109,83,226,53,244,162,212,213,213,48,139,223,239,114,185,191,81,90,167,66,156,254,
148,83,245,29,134,27,53,198,97,117,80,173,40,244,73,175,115,55,190,234,115,8,0,123,243,89,110,249,9,90,60,157,
134,127,229,174,163,183,91,179,206,210,183,141,207,218,35,238,171,49,126,89,172,245,137,228,236,55,163,93,67,229,166,121,
246,185,251,67,238,171,49,126,89,172,245,133,60,157,134,244,107,168,159,44,243,207,181,207,218,32,230,140,194,120,227,21,
158,176,171,228,252,55,163,93,68,123,177,206,223,250,185,251,76,143,186,108,193,249,98,179,214,20,241,12,55,163,93,70,
63,43,243,175,181,207,218,99,238,155,48,126,88,172,245,165,60,159,134,244,107,168,191,44,51,175,181,207,218,99,238,155,
31,252,175,89,235,10,121,63,13,232,215,81,30,235,243,167,254,170,126,211,32,230,76,120,241,197,170,253,97,79,16,195,
242,23,81,30,235,115,151,254,170,126,211,31,116,152,247,15,125,170,253,97,87,196,48,252,133,212,79,149,185,199,218,167,
237,16,115,22,57,249,86,175,214,20,241,28,63,33,117,17,238,175,55,127,234,167,237,50,62,232,113,187,255,0,26,85,
122,194,158,35,135,228,46,162,124,170,205,254,211,63,105,150,251,162,199,71,244,165,87,207,79,17,195,242,17,146,221,102,
111,246,153,245,145,247,71,142,126,84,170,249,233,226,24,126,66,31,43,51,143,180,207,172,159,186,44,119,242,165,87,207,
83,196,112,252,132,62,86,103,31,105,159,89,35,49,227,163,250,82,167,231,167,136,97,249,8,124,173,206,62,211,62,178,
62,233,113,239,202,181,95,61,60,67,15,200,69,249,91,156,125,166,125,99,238,147,29,252,173,85,243,211,196,48,252,133,
212,79,149,185,199,218,167,214,62,233,49,223,202,181,95,61,95,16,195,242,16,249,89,156,125,166,125,100,125,209,227,159,
149,42,190,122,120,142,31,144,137,242,175,55,251,76,250,201,251,163,199,63,42,84,252,244,241,28,63,33,15,149,121,191,
218,103,214,79,221,38,60,56,98,181,95,61,79,16,195,242,17,146,221,118,112,182,98,103,214,72,204,216,255,0,229,106,
175,158,167,136,97,185,8,203,229,134,115,246,169,245,146,51,62,96,31,210,245,127,61,79,39,225,189,26,234,50,91,177,
206,151,250,185,245,151,25,171,48,254,88,171,249,234,121,59,13,232,209,177,110,211,60,251,92,250,203,55,53,230,22,255,
0,76,214,122,197,30,91,134,244,107,168,206,59,181,207,23,250,201,251,68,156,215,152,9,254,56,172,245,137,228,220,55,
163,93,69,123,181,206,223,250,186,158,209,35,54,102,30,88,205,95,207,83,201,184,111,70,186,138,183,107,157,175,245,149,
61,160,115,102,97,183,241,205,95,207,79,38,225,189,26,234,47,203,108,239,237,147,246,135,221,110,98,27,12,102,175,231,
167,147,112,222,141,117,15,150,217,231,219,39,214,65,205,153,136,255,0,76,214,124,245,124,155,134,244,107,168,193,238,215,
60,127,235,42,123,69,126,234,179,23,229,154,207,88,175,147,112,222,141,117,24,252,180,207,62,217,83,218,43,247,83,152,
79,244,205,103,172,79,39,97,189,26,234,35,221,166,121,246,201,251,68,253,213,230,48,54,198,107,61,98,121,55,13,232,
215,80,249,107,158,125,178,125,99,238,175,49,223,248,230,179,231,167,147,112,222,141,15,150,217,231,218,231,214,71,221,86,
98,252,179,87,243,213,242,118,27,209,161,242,215,60,251,92,250,199,221,94,98,252,177,87,243,211,201,184,111,70,135,203,
108,247,237,115,235,7,53,230,43,239,140,214,122,196,242,110,27,209,174,162,61,218,231,159,107,159,89,31,117,89,132,139,
123,243,89,243,211,201,184,111,70,186,137,242,211,60,251,92,250,202,28,207,152,15,28,94,175,214,44,188,159,134,228,46,
163,91,221,134,116,246,226,167,237,15,186,108,127,242,181,95,172,79,39,225,249,11,168,159,43,179,159,181,79,218,35,238,
151,30,63,210,213,126,176,167,136,97,249,11,168,124,175,206,126,213,63,104,145,153,177,241,184,197,170,253,98,120,134,27,
144,186,130,221,126,114,191,213,79,218,31,116,216,249,254,150,170,249,233,228,252,55,33,23,229,134,115,246,169,245,145,247,
75,143,31,233,90,175,158,158,79,195,242,17,139,221,118,114,255,0,213,79,172,125,210,99,191,149,106,190,122,120,134,31,
144,135,202,220,227,237,51,235,31,116,152,245,255,0,141,106,190,122,120,134,31,144,135,202,220,227,237,51,235,31,116,152,
233,227,138,213,124,244,241,12,63,33,17,238,183,56,251,84,250,199,221,38,59,249,86,171,231,171,226,24,126,66,31,43,
51,143,181,79,172,125,209,227,191,149,106,190,122,120,134,31,144,135,202,204,227,237,51,235,32,230,44,115,242,173,87,172,
79,17,195,242,23,81,30,234,243,119,254,166,126,208,251,162,198,255,0,42,213,122,194,158,35,135,228,46,162,124,170,205,
254,211,63,105,145,247,67,141,223,248,210,171,214,20,241,26,28,133,212,79,149,57,183,218,103,214,99,151,25,197,167,218,
92,70,169,223,226,21,156,112,180,97,178,11,168,227,215,207,243,42,255,0,222,98,38,255,0,220,205,50,231,57,215,113,
36,246,147,117,190,201,108,58,185,78,82,119,147,187,42,85,48,35,146,1,178,2,108,133,177,60,148,101,72,114,80,202,
196,217,5,137,3,116,50,177,96,20,185,154,137,102,180,147,109,214,45,153,194,23,118,51,182,43,243,2,221,171,7,35,
153,26,55,218,102,100,54,120,22,185,236,11,7,61,71,38,158,31,93,182,179,169,133,97,50,226,21,161,131,197,137,187,
201,37,174,26,63,105,60,130,225,226,113,49,165,27,240,240,30,143,36,201,42,102,21,212,118,69,125,39,196,190,45,236,
72,245,53,14,96,142,58,74,72,131,33,136,105,107,71,111,50,87,81,4,238,231,55,173,159,66,197,74,10,49,195,97,
163,104,65,89,47,123,124,252,252,44,168,165,108,17,137,234,157,161,164,120,173,3,198,119,144,126,222,10,248,71,39,163,
3,15,19,141,8,248,108,67,178,224,92,47,161,124,118,46,115,66,170,179,83,156,216,175,28,68,217,205,105,227,229,60,
254,165,201,167,74,214,111,105,211,227,49,218,77,198,158,168,240,164,253,239,135,163,82,230,57,85,19,232,39,198,58,207,
208,23,46,16,185,231,113,56,157,22,245,235,247,26,14,121,61,215,92,148,142,150,115,108,196,69,194,200,209,37,116,101,
142,157,196,180,144,67,121,155,112,29,171,25,77,28,138,88,89,54,155,212,139,205,82,27,31,83,3,64,111,51,205,222,
95,98,198,52,238,244,164,108,175,139,80,143,130,164,181,112,243,244,247,108,70,163,165,39,137,91,148,108,117,210,173,112,
27,172,170,221,140,84,116,217,153,173,12,54,184,39,157,191,98,214,221,206,92,96,161,171,135,247,179,188,204,249,252,26,
143,172,7,76,210,93,177,129,197,163,129,119,236,29,247,236,88,40,105,202,220,11,111,119,121,202,158,43,197,168,105,173,
83,149,212,121,150,199,47,132,121,238,248,14,83,136,30,197,203,71,157,147,72,165,247,186,202,198,151,46,19,27,141,202,
201,26,102,238,200,37,83,1,116,40,66,216,176,10,92,201,34,193,187,236,163,51,81,44,1,60,150,38,197,22,199,231,
16,16,116,139,183,229,95,200,21,179,35,148,120,200,5,128,238,227,232,82,204,41,67,140,184,116,127,40,250,18,204,216,
167,14,62,194,218,163,63,135,244,44,108,248,141,138,112,229,27,212,149,198,148,8,131,153,44,39,115,19,205,219,126,209,
204,30,240,180,85,163,167,175,99,227,253,237,59,108,22,100,240,191,195,186,148,57,47,103,171,134,47,157,122,238,110,143,
7,173,54,164,121,215,253,76,164,106,253,19,193,223,65,238,92,127,58,159,211,217,198,190,60,94,227,183,94,3,26,237,
134,126,119,38,86,191,251,94,165,46,141,82,230,102,172,176,185,174,210,230,16,225,197,174,22,33,110,140,211,214,142,186,
182,30,81,122,50,90,248,158,167,251,233,49,58,55,55,110,55,229,205,100,164,153,199,157,25,68,196,69,142,238,3,184,
172,206,59,86,218,206,196,53,147,23,105,137,166,238,54,241,70,128,127,212,87,10,116,150,215,223,250,30,162,134,62,171,
122,52,214,222,47,53,124,100,204,179,213,208,208,135,26,233,12,211,114,164,128,216,159,207,118,250,71,119,30,224,176,133,
42,149,127,187,86,92,111,224,184,125,199,35,17,142,194,96,110,241,146,210,159,163,139,179,127,215,45,122,43,155,92,159,
18,56,213,248,237,93,112,107,36,99,25,3,63,123,167,143,104,217,228,28,207,121,221,115,168,224,225,75,90,218,246,190,
31,223,49,229,115,45,210,98,113,201,66,105,40,71,232,193,106,132,125,92,47,157,221,154,94,21,41,230,209,228,106,223,
224,209,212,188,101,71,197,212,87,194,38,177,29,107,252,197,93,8,241,24,60,85,94,83,41,214,200,120,200,239,73,89,
104,174,35,91,173,55,182,79,172,187,103,153,162,226,105,7,145,199,101,139,132,95,1,178,56,154,177,90,166,250,217,38,
166,160,180,106,153,228,95,240,141,209,83,143,17,148,177,117,218,90,83,111,167,88,109,67,155,107,181,167,232,77,11,146,
56,166,182,171,246,25,27,83,25,22,32,142,227,184,88,58,108,228,71,21,6,172,245,25,4,70,80,52,13,67,133,199,
15,57,88,185,104,237,55,70,143,133,94,106,191,239,143,188,194,248,139,110,8,59,29,239,201,108,82,185,196,169,69,198,
233,240,24,203,72,217,101,115,75,141,181,17,111,165,83,27,14,72,16,7,181,75,21,51,60,102,205,4,249,150,13,28,
186,114,178,77,157,10,12,70,90,26,150,203,25,59,141,46,104,252,32,120,133,198,173,65,85,141,153,221,229,185,173,76,
21,85,82,155,230,107,141,61,171,247,195,204,110,215,64,192,214,213,210,144,97,120,213,164,112,111,251,125,71,101,199,163,
55,244,39,181,29,182,99,135,138,75,19,135,250,18,215,110,47,211,220,238,159,1,165,214,109,199,130,228,104,157,71,134,
49,185,205,113,177,3,243,173,245,133,146,77,26,101,56,203,111,95,121,133,205,39,226,89,195,187,138,205,62,51,141,40,
55,244,117,150,15,35,103,18,57,41,99,40,205,173,76,204,0,63,24,14,192,111,251,86,29,7,45,43,253,34,238,132,
0,52,185,167,191,189,98,164,103,58,9,108,105,152,172,230,187,134,225,103,169,154,26,113,101,218,79,153,70,141,145,149,
205,184,39,115,64,185,219,177,104,156,19,59,60,62,38,81,86,123,14,157,53,94,135,49,192,217,192,220,22,157,252,199,
136,92,74,148,175,116,122,12,38,55,65,198,92,43,103,31,169,237,71,160,100,152,118,35,21,170,78,137,143,242,140,22,
39,243,135,63,40,93,116,163,86,139,243,54,30,210,21,112,89,140,45,93,218,124,107,83,245,174,30,149,175,164,214,174,
194,88,41,3,38,107,102,133,219,54,102,31,219,200,142,245,178,142,37,233,94,58,159,17,215,102,25,44,124,14,133,85,
165,7,178,75,247,169,174,126,141,135,142,196,48,249,169,166,208,224,44,119,107,184,7,5,222,81,175,25,171,159,50,204,
242,186,184,105,232,181,171,129,241,163,158,240,225,114,230,181,221,228,110,185,43,152,232,234,41,47,164,174,96,112,236,91,
19,56,114,69,126,165,89,138,5,160,141,189,8,152,112,79,97,141,192,142,33,101,115,68,163,98,45,218,169,137,8,75,
4,49,177,10,162,17,101,73,96,66,2,16,132,238,128,32,33,0,64,74,0,120,32,8,8,64,60,232,2,1,192,160,
39,138,128,133,65,54,64,16,15,42,0,128,132,4,249,208,16,80,19,100,2,200,80,132,0,33,73,221,66,132,1,44,
46,18,194,225,5,194,0,128,115,66,17,230,64,74,2,46,168,8,65,186,128,133,64,64,16,4,1,1,60,208,17,205,
1,61,200,7,36,4,32,8,2,0,128,148,4,32,8,2,0,128,158,40,7,52,41,54,82,229,176,75,150,196,168,91,
18,16,200,155,41,114,216,179,88,73,216,40,217,178,48,111,97,149,140,185,222,246,11,9,51,145,78,158,189,123,12,194,
192,217,130,221,225,97,210,114,149,150,168,234,47,28,46,121,54,27,118,158,11,25,77,35,117,42,18,155,212,142,174,29,
134,84,85,78,32,134,194,226,239,113,217,173,111,107,143,98,225,215,196,70,11,74,95,190,131,209,101,89,69,124,85,69,
70,151,14,215,192,151,27,230,247,236,218,123,58,74,113,21,59,40,40,97,112,96,185,47,224,231,118,184,158,95,176,108,
186,58,179,210,147,169,81,235,253,234,62,171,130,194,170,52,163,131,194,71,87,11,225,124,114,124,87,236,90,184,200,154,
122,90,8,116,197,166,105,7,225,113,104,242,124,175,169,33,9,213,119,122,151,111,232,97,136,196,225,240,48,209,167,105,
73,112,240,46,142,87,75,213,204,206,13,109,99,229,149,207,115,220,231,59,137,39,114,187,26,84,148,85,143,31,152,99,
229,86,78,77,221,189,183,103,62,89,72,117,239,191,127,0,185,81,141,206,146,181,102,157,239,250,26,111,185,220,253,43,
114,58,170,151,150,182,83,169,55,185,244,149,150,145,171,192,61,172,184,141,172,221,224,247,14,126,126,197,141,239,176,223,
26,106,26,230,191,127,15,121,142,73,222,225,103,58,205,31,130,22,81,130,91,13,21,113,18,150,166,245,46,3,85,242,
52,157,138,220,162,206,186,165,88,183,168,199,171,176,44,172,104,115,226,44,194,227,198,253,225,70,103,7,39,180,217,97,
107,91,169,228,134,142,36,118,119,119,173,77,55,169,28,250,110,49,90,83,216,182,254,248,248,141,41,230,50,204,95,107,
95,128,28,26,57,5,190,16,178,177,213,98,113,30,22,110,93,156,75,129,122,140,37,215,226,182,28,71,43,149,113,28,
46,170,48,148,138,149,76,24,40,24,3,154,151,9,22,1,75,155,20,75,144,26,56,217,77,166,198,148,74,245,160,15,
21,160,158,244,209,49,240,201,125,20,58,199,184,89,206,54,227,220,173,146,39,132,148,181,55,168,130,15,98,168,197,166,
69,213,49,184,186,150,23,8,5,210,197,185,32,165,139,114,117,18,55,42,88,186,111,97,191,14,47,80,214,8,234,127,
116,176,11,13,103,198,104,238,119,236,55,92,105,225,98,221,227,169,157,214,31,61,175,24,168,87,254,36,86,173,123,87,
67,248,59,163,110,41,41,170,152,4,79,13,113,254,77,199,127,48,224,124,203,76,163,56,61,125,103,101,70,181,12,82,
181,55,103,196,251,182,63,83,191,49,46,136,135,144,73,4,114,189,190,180,82,185,148,232,180,236,253,253,230,189,102,53,
35,218,98,161,140,82,198,118,46,7,84,142,29,238,228,59,133,130,219,75,8,150,186,143,73,246,117,119,156,28,118,232,
39,52,233,225,35,224,226,248,111,121,190,153,112,46,104,164,186,78,74,230,30,114,225,9,113,116,23,23,218,200,46,90,
215,227,101,12,237,125,164,106,3,97,233,75,7,52,182,2,117,27,147,116,38,147,123,72,243,170,98,200,5,8,93,175,
124,111,14,141,229,174,28,193,178,141,38,172,205,144,169,42,114,210,131,179,230,55,69,107,42,0,109,80,180,150,176,153,
163,143,115,135,63,40,90,29,39,15,161,179,139,184,237,86,97,28,66,182,39,84,185,75,254,75,135,165,107,230,101,100,
129,205,181,197,193,23,4,27,130,59,65,230,145,154,102,53,112,242,143,71,7,232,248,76,90,13,236,22,119,56,222,15,
93,138,233,60,135,122,183,48,113,226,43,101,76,44,77,205,247,41,98,221,189,108,179,92,66,141,27,33,54,142,182,29,
136,182,54,154,106,135,55,169,125,200,113,23,208,79,111,113,230,60,252,151,14,189,11,249,209,219,239,253,120,143,73,149,
102,170,154,116,43,63,49,240,241,55,255,0,23,178,75,215,181,17,81,76,230,185,197,141,34,219,22,113,45,246,142,244,
133,77,90,201,138,194,52,219,130,233,92,43,189,113,51,69,215,189,248,174,66,58,137,38,84,147,110,60,57,42,107,114,
29,99,199,7,58,220,56,221,52,80,240,178,92,37,217,83,43,54,14,176,60,69,175,127,42,197,211,76,219,79,23,82,
26,147,50,50,113,167,227,89,221,173,223,232,88,184,27,161,137,86,219,175,155,184,206,199,177,227,121,35,183,99,174,44,
181,180,215,1,204,133,72,79,108,151,175,87,239,212,204,135,169,184,2,88,247,230,46,1,242,172,124,238,35,123,240,77,
217,73,126,248,201,117,163,0,143,79,16,17,107,44,173,77,106,12,156,181,220,77,185,218,197,71,11,150,158,37,197,255,
0,224,223,167,172,112,105,189,192,29,191,236,184,243,165,115,184,195,99,218,90,255,0,125,71,106,131,22,49,60,9,30,
52,56,89,205,112,187,92,59,15,111,157,112,43,97,180,182,45,103,172,203,51,191,5,47,61,249,175,109,245,166,185,248,
31,172,232,205,67,65,137,211,22,69,104,218,237,195,92,110,208,123,90,121,121,14,197,113,161,90,165,25,93,235,253,240,
157,222,35,46,193,230,84,180,41,234,79,93,184,47,199,23,193,208,245,53,170,231,148,197,114,253,85,12,218,102,140,182,
252,13,188,87,14,208,87,113,134,198,194,162,188,89,243,140,231,115,24,140,20,244,106,198,220,92,79,157,51,135,53,51,
162,54,112,183,149,118,17,168,153,228,49,24,57,83,118,106,198,179,152,182,166,112,101,76,161,105,228,173,205,110,12,131,
184,179,183,239,67,22,174,172,202,57,164,21,146,102,169,65,162,182,237,89,24,88,89,9,98,8,66,52,44,132,177,10,
220,150,22,75,146,196,88,170,75,11,40,44,44,168,176,177,80,88,89,81,97,100,37,133,144,11,32,30,100,2,202,2,
21,4,160,22,239,66,216,155,40,44,8,84,88,132,22,36,4,2,200,44,44,130,196,89,65,98,108,133,176,178,92,88,
32,8,2,92,182,22,80,88,148,22,34,202,220,88,32,176,65,96,132,176,64,16,4,3,202,168,22,66,17,109,248,160,
176,178,11,11,32,22,64,8,64,45,178,11,11,32,176,80,15,34,160,40,44,44,128,91,117,64,178,11,2,55,64,71,
149,8,77,144,182,22,221,5,133,148,22,22,75,139,19,100,185,108,72,10,25,40,147,167,100,185,150,136,178,151,46,137,
54,75,139,22,17,187,176,169,115,98,166,248,139,54,51,207,208,163,102,200,210,124,38,120,217,226,145,101,173,179,149,74,
26,172,100,108,69,219,91,101,139,149,142,68,40,185,27,112,209,131,185,23,61,252,22,137,213,103,101,67,47,79,106,214,
117,168,112,138,170,218,166,65,77,25,113,59,146,118,13,29,167,185,112,235,98,161,78,46,82,103,163,203,114,44,78,54,
172,104,208,141,223,82,75,141,241,47,127,1,237,233,176,170,124,42,144,67,43,128,103,198,117,135,143,41,237,61,131,176,
46,130,166,38,85,229,164,182,246,35,235,184,60,146,134,85,69,82,168,245,109,124,169,62,55,196,151,2,224,233,52,171,
241,70,8,140,20,225,145,176,113,104,222,254,94,213,190,142,29,223,74,91,78,167,51,206,32,161,224,168,90,43,139,191,
143,220,121,185,167,145,239,112,23,117,251,183,93,172,32,145,224,241,24,154,147,109,45,102,179,163,126,171,144,47,111,48,
91,83,71,6,116,167,125,102,33,0,115,92,93,51,1,28,175,197,103,167,110,3,140,176,234,73,183,53,116,97,116,180,
209,109,227,30,90,134,235,53,25,72,226,206,181,10,90,181,190,115,9,173,142,51,120,227,185,228,231,248,199,209,192,45,
138,147,123,89,197,150,62,20,245,194,58,248,222,183,220,141,105,171,38,146,197,207,189,182,23,228,182,194,148,99,177,28,
12,70,62,173,77,114,145,170,231,23,94,228,173,169,88,235,231,55,45,165,111,101,145,174,246,50,49,183,222,215,43,6,
236,110,167,22,205,128,192,222,55,191,214,181,222,231,57,83,209,218,107,79,38,163,165,191,20,125,107,108,35,109,108,224,
98,106,233,61,24,236,70,191,53,176,225,21,39,177,84,96,217,4,42,98,208,66,146,2,140,201,34,224,21,12,212,88,
47,108,124,44,231,118,242,10,89,189,165,148,227,79,102,183,217,250,152,137,36,238,110,179,56,238,77,237,33,12,73,186,
22,224,27,20,42,118,45,118,145,197,67,59,166,71,0,169,139,86,32,33,138,100,221,12,133,194,11,139,160,185,42,22,
226,252,146,197,185,180,204,70,178,54,6,54,161,228,14,23,179,173,233,90,157,8,55,118,142,194,158,107,138,167,21,24,
212,118,92,118,126,251,154,119,91,142,182,226,232,75,139,161,46,57,161,110,47,189,208,94,196,151,19,220,18,197,114,185,
84,48,39,100,40,64,57,32,28,208,165,130,134,72,217,167,168,116,62,41,26,227,38,229,132,253,35,176,247,173,83,134,
150,190,19,159,134,197,74,143,154,245,197,237,95,21,196,249,250,238,108,1,20,132,190,50,92,222,96,141,199,151,218,181,
235,90,153,206,94,14,167,159,79,90,253,237,239,90,138,62,45,201,183,30,42,169,26,167,64,192,230,16,59,86,196,206,
28,169,180,82,251,110,111,101,145,172,121,46,132,92,197,217,127,34,197,155,161,115,163,79,80,233,24,216,158,224,215,55,
102,61,220,45,242,92,126,163,203,200,184,211,166,147,186,253,243,157,230,23,21,42,145,84,230,236,214,198,248,184,159,55,
19,224,217,176,189,83,26,242,75,98,44,112,248,192,157,252,253,190,80,177,166,218,225,185,179,25,74,51,214,163,103,195,
199,235,227,233,71,61,205,32,238,185,41,157,52,161,96,88,52,220,29,251,18,250,200,233,171,93,51,19,184,115,89,156,
121,6,18,15,98,52,33,38,153,144,60,139,111,117,141,141,202,163,69,196,158,45,174,71,144,172,116,77,170,174,171,18,
38,123,126,35,136,242,40,226,158,211,56,215,148,62,139,177,149,179,72,13,137,14,29,237,11,7,4,114,35,136,154,219,
175,212,140,204,169,144,58,237,219,200,0,88,56,35,149,12,85,68,238,141,136,234,46,110,230,249,72,54,37,107,148,14,
117,28,85,245,201,29,140,63,19,100,76,108,79,107,154,57,72,211,127,72,230,23,6,190,29,203,90,61,62,87,156,70,
148,85,57,166,185,215,197,112,163,211,83,86,178,106,35,79,38,137,161,119,35,187,124,160,254,9,93,85,74,78,50,210,
90,159,239,172,247,248,76,194,53,168,58,51,180,160,250,186,83,250,172,226,98,120,67,216,195,44,77,235,33,227,118,143,
139,249,205,229,229,224,185,248,124,82,110,207,83,253,236,103,145,206,50,57,65,58,148,214,148,57,150,207,234,143,7,74,
212,207,53,53,39,140,75,163,3,243,118,93,172,42,243,158,11,17,129,214,219,143,81,172,234,51,107,180,121,150,213,87,
140,224,79,0,218,188,77,119,192,230,157,193,11,98,157,206,20,240,210,142,212,98,44,178,205,51,140,233,216,166,134,147,
191,208,178,185,175,66,44,131,11,173,112,9,243,34,146,49,120,121,109,72,117,50,17,187,29,232,87,77,113,143,23,159,
10,100,117,78,230,210,174,146,48,240,50,225,69,11,123,146,230,183,11,21,35,101,149,204,28,72,178,17,196,89,9,97,
184,65,98,57,33,44,56,170,65,205,0,178,11,11,32,22,64,44,128,139,33,44,74,92,162,201,112,16,4,185,108,16,
88,37,197,134,202,11,19,100,22,33,10,77,144,88,89,11,97,100,22,22,65,162,78,148,46,137,58,84,185,116,70,148,
184,209,22,75,141,17,109,210,227,68,139,109,189,213,38,137,22,66,88,89,5,133,144,150,8,44,66,18,193,5,130,11,
4,184,176,86,228,176,75,128,151,1,0,75,128,128,32,28,208,88,32,22,75,139,11,108,151,22,8,44,18,229,176,75,
146,196,216,168,100,162,78,155,240,66,232,141,42,92,186,36,217,46,91,18,214,146,235,1,115,220,163,102,113,139,147,178,
54,27,73,49,252,16,60,235,91,169,20,115,35,130,170,248,11,154,71,180,95,67,138,199,194,166,109,120,25,71,93,174,
64,136,238,52,17,230,87,75,156,138,139,90,180,108,102,109,43,203,65,119,139,126,213,131,168,182,35,149,28,28,218,187,
212,93,176,180,27,29,251,214,46,108,217,28,60,83,214,102,138,6,184,236,219,172,37,54,114,232,225,163,45,136,221,138,
137,196,92,54,221,203,143,42,199,107,71,47,109,93,35,183,133,96,242,204,238,177,205,107,33,22,188,175,224,15,96,237,
43,129,137,197,40,171,112,241,30,183,36,200,106,86,126,18,74,208,91,100,246,122,184,217,235,226,172,160,195,40,250,154,
77,45,39,119,61,219,185,199,180,174,150,84,170,86,150,148,207,166,81,199,224,242,218,30,11,13,171,141,189,173,241,191,
135,2,60,254,35,139,210,200,247,135,75,51,221,204,130,0,62,117,217,80,194,205,37,100,143,25,154,103,184,106,146,146,
114,147,126,165,218,112,42,49,42,118,159,189,194,0,254,219,137,250,172,187,26,116,36,246,179,197,226,179,106,17,250,16,
235,109,251,172,106,63,23,187,11,67,26,203,241,12,140,111,233,43,122,194,235,253,78,182,121,237,226,210,73,116,69,124,
91,53,95,137,206,93,179,172,60,141,7,232,11,106,195,196,235,231,156,86,111,83,178,232,95,4,107,201,87,51,133,157,
51,200,239,43,100,105,37,177,28,42,184,234,146,86,148,219,70,3,59,185,19,233,91,116,17,194,120,135,192,98,116,132,
157,247,89,40,154,37,85,189,165,11,150,86,53,57,17,123,161,142,149,204,140,96,59,159,66,197,179,124,32,158,182,102,
107,128,32,218,192,44,26,57,49,146,77,50,179,206,64,183,225,145,111,205,30,213,97,14,163,28,78,37,165,111,173,238,
93,230,170,220,117,173,149,60,56,33,131,33,100,98,55,186,2,64,237,81,153,165,198,100,13,39,134,195,153,88,220,218,
163,125,133,30,241,193,135,110,222,213,82,227,53,206,107,100,76,123,44,141,2,221,168,93,18,15,114,182,48,97,44,5,
239,193,44,46,57,160,36,56,130,163,70,74,109,17,205,8,16,4,23,39,146,22,224,20,23,23,66,220,155,161,110,85,
91,24,92,40,2,160,93,65,112,169,2,88,4,1,44,46,20,45,201,186,22,227,154,11,139,161,110,88,29,148,50,76,
187,37,124,111,15,97,45,112,224,66,198,81,77,89,155,169,213,149,57,41,65,217,163,122,58,168,165,104,107,152,25,39,
110,171,55,253,190,165,161,211,113,214,158,163,182,165,141,167,85,40,202,54,151,77,151,233,238,232,34,77,38,66,215,177,
205,112,226,56,20,142,203,161,85,167,45,25,38,159,105,137,241,180,184,152,245,105,190,215,227,231,89,169,113,156,90,148,
147,109,195,103,111,172,199,176,252,27,158,245,150,211,78,165,192,1,113,41,168,170,82,102,70,56,242,43,22,141,208,155,
224,54,227,169,212,230,176,158,27,2,86,153,83,182,179,178,163,139,210,106,15,212,36,100,50,55,239,110,44,127,54,191,
131,188,135,151,144,162,114,91,118,10,180,233,84,94,99,180,184,158,199,208,248,58,31,89,172,88,230,146,8,177,239,91,
83,76,224,74,156,163,116,209,66,203,14,71,200,178,185,169,194,197,45,183,53,110,107,113,39,113,191,52,34,38,230,252,
20,51,185,33,199,204,150,50,83,101,218,251,11,22,7,14,240,177,104,221,26,150,212,213,204,140,150,38,146,93,11,207,
230,187,135,208,177,113,111,99,55,66,181,56,187,202,15,175,244,54,233,223,78,247,0,214,74,93,217,112,79,212,180,77,
73,29,158,22,165,9,189,73,223,213,220,111,194,234,54,216,189,211,55,180,248,191,82,227,201,77,236,183,105,220,208,150,
22,54,114,114,94,207,187,105,179,13,109,44,114,151,71,136,136,192,60,93,19,129,35,205,117,170,116,102,214,184,95,214,
142,118,31,49,195,211,157,225,95,70,220,113,149,251,46,119,240,252,110,150,55,183,172,173,134,75,142,33,143,27,122,23,
93,95,7,54,181,69,174,163,217,101,155,162,195,66,75,194,86,139,191,52,151,192,222,159,14,194,171,227,53,17,24,220,
15,200,112,27,249,87,30,24,138,212,158,139,59,140,78,85,151,99,227,225,169,180,239,196,215,254,58,206,20,244,152,101,
52,142,100,244,117,129,227,240,100,120,31,80,93,132,42,213,154,188,100,172,120,252,78,7,47,195,73,198,173,41,223,137,
180,189,200,231,84,123,215,164,233,163,191,102,162,118,250,87,42,30,23,134,71,73,137,242,125,154,141,46,182,251,206,100,
207,167,6,241,211,177,182,237,221,114,224,165,194,207,61,136,157,4,255,0,135,77,35,85,207,219,191,179,128,91,82,58,
249,84,49,185,206,181,174,64,29,139,36,145,162,115,109,90,230,7,95,81,220,159,58,216,142,36,158,178,165,214,89,36,
106,114,177,67,114,47,197,83,91,185,83,115,185,10,152,189,123,80,209,182,215,75,152,232,21,45,236,86,230,46,60,69,
116,158,197,110,99,160,201,208,123,18,228,208,101,116,148,185,52,69,149,49,177,22,66,88,88,246,32,176,177,65,98,16,
88,157,208,88,32,176,221,5,135,36,22,38,200,91,17,107,160,177,54,65,96,2,22,196,219,185,75,151,68,105,75,151,
68,157,41,115,45,2,193,161,75,153,104,0,203,169,115,37,76,157,9,114,248,50,67,7,4,185,85,50,194,35,222,177,
210,51,84,71,86,154,67,193,49,213,155,43,164,60,17,26,15,98,92,197,211,42,89,220,173,204,28,8,211,101,110,96,
224,87,74,183,49,209,4,108,151,26,36,89,46,77,17,100,185,52,72,211,229,84,154,36,89,9,97,100,37,130,0,130,
193,5,130,11,4,32,64,44,133,8,44,44,130,192,11,161,82,39,73,186,92,186,35,78,251,169,113,162,78,158,228,185,
116,64,29,201,113,98,193,135,141,141,148,185,177,65,178,67,20,185,146,129,96,198,243,62,133,27,51,80,92,44,184,142,
61,205,205,190,181,28,153,182,52,169,189,172,202,36,141,160,105,110,155,112,178,195,69,179,144,170,194,59,21,172,88,204,
93,203,233,186,154,54,51,117,220,139,53,199,253,212,104,217,25,153,155,57,104,181,201,90,220,46,114,99,137,113,86,54,
153,86,247,13,38,229,163,128,118,235,84,169,36,118,52,241,210,146,179,217,207,172,204,42,32,115,64,117,56,39,180,1,
236,90,221,57,45,140,229,199,21,74,73,41,66,253,93,198,229,44,161,242,182,56,232,67,221,200,52,5,166,164,108,174,
228,118,152,42,234,115,80,133,11,190,107,119,118,157,250,99,67,79,8,154,165,176,189,247,218,40,183,31,164,239,216,23,
91,81,84,147,209,133,250,95,113,236,176,146,193,208,130,171,93,69,190,76,117,175,92,190,11,172,215,196,113,217,38,179,
24,246,177,141,224,216,198,155,5,178,134,13,71,91,56,121,174,233,106,86,243,98,212,82,216,150,171,28,9,177,25,136,
177,121,218,252,77,236,187,40,80,137,226,241,25,173,93,151,52,36,169,113,60,79,149,114,99,77,29,53,92,92,153,170,
247,185,198,229,109,74,199,95,82,163,150,182,99,115,247,89,36,104,148,204,110,38,252,86,105,26,39,38,202,93,100,106,
185,91,158,72,98,228,200,230,134,36,216,157,144,169,22,107,108,163,102,113,141,140,141,115,91,248,55,61,252,22,45,92,
228,66,81,143,5,193,147,171,55,22,46,229,216,17,70,230,50,173,224,222,173,190,227,88,159,26,247,36,243,37,109,71,
6,79,93,200,185,178,18,224,238,132,122,200,178,183,37,139,0,84,51,72,182,205,96,37,77,166,110,209,90,202,185,199,
77,129,219,141,149,75,132,215,57,234,178,122,140,100,172,141,68,33,9,64,217,4,118,42,98,69,247,84,132,148,4,32,
8,9,186,150,45,200,190,200,66,82,197,9,96,59,210,194,225,66,220,32,185,11,35,17,116,1,0,186,11,132,2,253,
232,5,208,4,4,168,80,128,93,44,91,146,160,184,190,200,91,146,10,25,92,144,84,177,83,51,197,84,88,208,201,27,
214,48,112,4,216,143,33,229,245,45,114,167,125,107,83,57,180,113,142,11,70,107,74,61,171,161,240,123,185,141,152,244,
205,97,7,140,126,65,22,119,163,159,153,106,149,227,244,142,117,45,26,218,168,235,124,92,63,175,171,168,169,181,254,46,
227,136,42,163,25,91,136,134,24,195,174,224,235,118,52,170,239,192,97,13,4,239,37,212,86,237,38,226,222,66,169,131,
105,149,190,219,43,99,11,241,25,90,235,187,117,139,70,248,206,239,89,156,104,115,70,173,135,149,107,119,224,57,177,208,
146,243,138,58,35,107,181,205,63,90,170,92,102,153,210,213,120,181,241,40,97,112,27,129,191,97,186,203,73,26,157,9,
45,165,76,124,191,98,186,70,14,145,77,4,158,5,91,154,244,27,44,35,60,64,219,183,130,141,155,35,73,237,75,80,
50,68,209,187,203,143,99,119,250,74,170,45,240,24,186,180,227,181,223,163,189,148,21,28,44,192,62,149,116,13,126,53,
196,129,152,158,47,119,147,130,104,216,142,187,150,214,26,242,13,218,124,225,26,227,44,42,53,173,25,155,41,38,230,224,
172,28,78,84,107,183,180,207,28,218,118,5,107,148,46,114,232,226,52,118,27,240,87,150,58,196,146,211,177,5,113,231,
66,231,115,134,204,221,55,103,179,136,217,24,213,84,44,108,101,205,169,167,28,34,155,112,222,224,120,143,169,105,241,72,
73,223,99,227,95,189,103,96,183,67,136,163,21,77,181,82,159,38,90,210,230,79,106,245,106,230,32,203,65,88,7,82,
247,83,202,127,147,147,113,230,60,10,186,53,41,253,37,117,198,96,235,96,241,159,221,61,9,62,7,179,212,246,62,199,
204,98,159,14,157,173,185,96,112,237,110,225,103,10,241,103,31,17,149,86,138,187,87,71,54,72,30,219,237,112,57,133,
202,140,211,58,42,184,105,68,195,101,153,197,113,42,91,113,107,89,91,216,194,80,186,49,22,158,97,102,153,197,148,25,
26,85,185,52,108,69,182,219,100,49,183,17,93,68,127,186,182,53,233,52,72,112,39,198,104,242,141,146,214,50,210,82,
218,137,241,57,106,186,154,204,173,30,2,183,111,122,182,49,186,4,180,242,77,102,45,166,86,192,240,86,228,209,76,130,
219,30,10,166,96,225,98,52,171,115,29,17,165,46,52,72,182,233,114,52,44,169,44,44,165,197,134,148,185,108,78,148,
185,116,73,183,114,151,42,136,210,131,68,1,186,92,186,37,131,84,185,146,129,58,20,185,154,166,72,140,246,37,204,149,
50,194,34,177,114,54,42,44,187,98,223,101,52,141,138,137,234,178,135,70,185,207,60,212,56,101,188,18,90,138,120,207,
223,171,101,112,134,154,17,204,190,87,217,162,222,114,177,157,88,195,233,51,101,44,37,106,183,116,163,116,184,120,58,207,
160,83,244,97,208,254,92,179,58,68,233,158,158,106,198,58,210,97,153,70,137,216,131,199,113,157,214,96,55,238,82,50,
148,190,140,122,201,85,82,167,170,115,187,230,239,214,115,113,41,125,206,180,144,8,176,140,27,164,92,65,219,222,162,170,
170,158,11,254,139,65,81,199,16,246,89,25,210,173,150,197,255,0,17,77,244,52,143,37,84,254,143,106,38,119,128,197,
152,232,90,126,40,148,199,56,30,91,88,173,14,24,181,201,125,104,239,40,98,119,57,83,85,79,13,14,127,54,75,188,
215,147,47,210,212,23,59,6,197,105,235,173,191,84,240,98,151,208,120,249,150,175,27,157,63,239,224,227,207,181,29,131,
220,254,23,21,121,101,88,168,214,254,87,230,79,169,234,126,163,145,37,43,161,153,208,203,27,153,32,226,215,11,16,185,
81,169,164,180,147,212,116,21,112,146,165,55,74,164,90,146,224,122,153,78,160,158,74,233,154,158,25,179,27,160,183,37,
146,153,162,88,99,25,139,185,103,164,105,116,10,24,213,210,53,186,69,75,21,185,173,211,42,88,85,185,131,129,26,85,
185,139,137,26,85,185,139,129,5,169,115,23,18,8,86,228,209,34,221,201,115,29,17,109,208,88,139,43,113,97,100,26,
34,219,33,44,44,130,195,100,22,8,80,128,145,110,106,50,162,194,215,224,161,154,104,176,181,148,51,86,30,40,226,16,
106,67,80,28,44,18,197,210,75,97,4,165,140,92,152,185,64,155,36,17,218,134,73,150,186,134,87,39,116,50,44,223,
141,178,197,155,35,183,81,153,160,149,131,103,42,17,108,206,200,92,77,236,181,185,163,151,79,15,38,109,67,73,43,220,
26,216,220,226,123,182,90,167,85,45,172,236,48,248,42,147,105,40,182,110,70,104,225,109,220,238,177,255,0,33,159,180,
240,11,67,240,146,217,169,29,173,41,97,104,175,57,233,75,137,124,94,197,218,92,213,201,212,57,164,136,216,119,210,206,
99,191,183,206,177,240,106,247,225,54,75,27,61,7,22,237,23,192,190,60,47,214,105,75,90,99,30,43,138,223,26,55,
58,154,185,131,166,181,51,84,215,74,255,0,140,224,239,206,11,114,163,21,176,224,75,50,169,63,164,239,210,99,125,68,
110,226,8,39,107,131,251,22,74,155,71,30,120,184,75,106,49,151,178,246,235,5,185,94,225,100,162,248,141,50,171,11,
219,72,18,75,110,27,113,218,55,64,219,106,233,106,49,29,36,92,60,95,176,236,179,87,56,242,209,122,211,42,121,119,
170,107,100,105,226,85,185,28,74,150,158,197,76,28,88,178,18,197,154,221,212,108,206,49,50,108,198,124,81,168,246,242,
243,44,54,155,236,160,182,107,231,238,239,49,23,233,59,88,149,154,141,205,18,169,163,176,197,123,172,206,53,238,66,16,
91,146,18,196,128,134,74,36,134,142,119,42,92,201,69,112,135,56,55,97,185,250,17,43,150,82,81,212,140,110,113,38,
247,186,205,28,121,73,183,118,85,12,110,16,129,91,11,139,161,2,11,144,85,35,8,66,16,4,1,0,64,74,0,133,
38,232,46,16,16,128,132,32,64,57,160,37,0,230,128,32,33,1,40,91,139,160,23,65,112,128,149,10,46,168,10,88,
92,149,12,174,46,130,228,135,88,221,12,148,172,103,21,146,144,209,33,235,26,54,26,184,250,120,173,110,148,120,53,28,
197,143,168,236,167,231,37,199,183,175,105,155,172,167,145,167,198,115,15,246,133,199,164,44,52,100,142,79,134,161,81,109,
105,243,247,174,226,58,167,150,106,109,156,222,214,155,166,146,216,79,1,38,180,150,181,205,172,104,55,220,122,82,228,84,
223,9,58,109,216,151,51,80,177,96,72,59,144,177,51,77,173,165,196,69,219,180,17,126,193,117,28,173,180,217,26,46,
90,226,133,223,25,187,158,214,249,72,250,147,83,216,139,121,211,119,148,146,234,255,0,201,6,182,205,177,26,207,47,20,
1,245,34,165,115,25,102,22,86,218,250,23,113,129,213,114,19,112,198,55,190,215,91,21,36,113,39,143,155,216,146,48,
186,71,191,119,184,187,202,182,36,150,195,139,58,178,158,185,59,149,186,182,53,220,93,44,52,134,174,221,210,197,210,36,
56,242,42,88,170,77,108,50,7,243,60,123,86,45,27,227,83,140,185,126,219,44,108,108,117,11,182,99,205,71,19,108,
43,190,19,51,37,23,55,43,91,137,202,167,93,112,150,113,176,216,109,216,162,54,75,81,177,77,138,84,210,184,117,111,
212,62,75,183,11,93,76,60,39,180,230,96,243,156,70,21,249,142,235,137,157,72,235,112,234,246,6,206,27,4,199,155,
254,45,255,0,56,112,243,174,28,168,213,165,174,58,215,239,128,244,116,115,12,14,62,42,53,150,132,223,30,207,105,108,
245,245,149,168,195,27,29,181,182,215,224,120,131,228,42,195,16,222,195,12,86,78,161,109,53,183,214,189,79,135,213,115,
81,212,13,212,52,187,204,183,170,207,132,235,37,150,70,250,153,134,74,54,135,146,72,4,158,4,217,103,26,174,199,22,
174,2,42,87,122,187,13,119,210,216,159,28,91,182,235,98,168,112,170,96,146,225,48,152,7,30,177,190,66,86,197,62,
99,137,44,50,229,35,25,137,156,223,115,220,46,178,210,102,169,81,138,218,204,101,160,15,22,235,36,205,14,9,108,40,
123,22,72,212,238,66,166,33,1,36,59,152,82,229,113,96,2,140,177,76,182,145,205,75,153,104,162,11,15,43,37,201,
224,223,1,5,167,154,183,49,112,35,74,92,154,4,134,165,198,129,58,15,98,151,51,84,217,61,90,105,25,120,50,122,
181,52,139,224,137,17,155,166,145,146,164,203,8,202,154,70,106,145,113,26,199,72,219,26,37,196,36,158,11,23,35,116,
104,51,51,41,238,176,117,13,244,240,183,50,248,62,145,227,5,142,157,246,28,159,23,80,87,145,238,168,242,246,91,201,
248,84,56,238,125,142,74,154,185,91,214,81,101,200,157,166,73,135,39,206,239,228,217,221,196,246,30,3,92,101,42,175,
70,151,173,247,27,241,52,40,101,208,85,113,138,242,122,227,14,30,153,113,46,99,131,154,250,70,205,217,206,40,240,250,
186,193,69,131,195,181,62,15,135,142,162,146,33,200,104,31,24,247,186,229,115,105,97,225,79,90,219,199,194,121,140,102,
101,136,198,59,77,218,60,75,82,94,163,133,69,66,247,185,162,199,200,183,28,20,143,119,151,242,37,86,52,3,98,129,
206,113,224,44,176,114,177,182,48,185,124,107,163,202,220,37,164,201,3,133,187,66,154,70,110,157,143,21,91,135,203,17,
35,73,4,31,66,200,199,90,119,43,29,116,250,91,6,34,223,11,128,112,212,126,248,207,205,119,236,43,137,83,10,175,
165,75,205,125,143,212,122,28,38,127,55,21,71,30,188,45,53,199,244,163,209,45,190,166,111,248,28,38,6,212,65,40,
158,149,231,72,150,214,44,119,201,120,228,123,215,5,212,146,147,132,149,164,184,62,40,245,113,193,81,149,40,226,40,79,
78,140,181,41,112,167,201,154,224,124,79,99,48,205,66,65,59,108,179,141,99,139,95,46,105,236,53,31,74,70,214,91,
149,67,173,169,131,104,192,248,8,228,182,41,156,57,225,153,137,208,217,102,166,113,167,135,177,137,209,21,146,145,162,84,
89,67,25,236,89,105,26,93,50,165,150,228,173,204,60,25,82,197,110,96,233,145,167,117,110,98,224,65,106,183,49,112,
34,219,165,200,226,65,10,220,197,196,139,27,33,44,44,80,150,34,201,113,97,167,117,110,75,17,100,185,44,44,151,2,
201,114,216,148,32,186,134,73,147,185,66,235,96,52,148,184,81,108,184,99,173,195,110,213,46,108,80,123,70,130,165,203,
160,203,54,55,18,163,145,156,105,54,102,101,59,138,193,204,229,67,10,217,149,180,227,110,107,7,80,228,71,8,141,152,
169,3,157,176,250,46,181,74,173,142,125,28,18,147,212,109,54,142,38,51,92,143,210,209,196,145,178,210,234,183,169,29,
148,48,20,224,180,230,236,187,8,117,109,29,57,180,49,153,92,56,19,193,85,74,115,215,39,99,25,230,24,92,59,181,
40,233,62,207,223,168,211,154,174,122,147,227,186,195,228,183,96,183,194,148,97,176,234,241,24,234,184,151,231,189,92,72,
134,59,73,29,157,202,181,115,10,115,209,98,90,162,5,174,54,82,52,203,91,24,210,53,31,33,113,230,74,222,163,99,
172,157,87,35,25,146,219,0,178,81,52,202,165,182,20,215,222,178,177,171,76,169,119,105,75,24,57,17,171,125,149,177,
142,145,58,207,50,165,140,188,35,227,36,60,131,200,121,18,197,85,29,204,129,237,38,206,58,124,203,23,22,111,141,72,
189,186,139,13,36,113,39,200,163,185,156,108,249,201,241,123,61,42,107,47,154,65,118,157,198,201,98,57,219,97,136,188,
149,177,35,143,41,178,170,154,197,144,150,34,200,44,88,52,169,115,56,196,23,49,191,218,61,201,102,195,148,99,206,99,
47,39,201,216,22,73,88,211,41,182,84,149,76,28,136,67,27,133,72,16,151,34,234,139,132,1,0,40,66,57,236,128,
113,64,74,2,57,160,8,2,2,80,13,208,0,128,110,128,132,3,116,4,160,33,0,64,74,2,16,19,193,0,80,16,
168,8,9,186,22,226,232,46,46,128,93,5,201,80,161,44,2,133,185,32,144,150,50,76,176,54,55,10,88,205,59,59,
150,235,36,111,9,29,111,42,154,41,240,27,60,53,72,236,147,29,108,135,240,207,165,52,81,60,52,223,9,102,207,51,
69,132,135,208,163,132,95,1,178,56,154,177,86,82,36,84,75,127,26,71,56,118,18,166,130,226,42,197,84,190,185,54,
91,91,93,191,210,165,154,51,117,20,138,155,249,66,166,12,169,27,170,96,209,85,76,8,60,85,48,100,42,65,229,8,
75,128,80,202,229,131,138,141,25,41,22,4,88,246,172,77,137,171,22,105,223,117,26,50,140,184,203,7,217,75,27,84,
236,100,108,246,22,113,217,98,225,196,110,134,34,218,153,103,57,167,112,108,162,76,206,82,139,214,139,53,196,112,62,133,
26,51,132,218,216,109,65,137,85,210,198,89,12,167,65,55,49,184,7,48,249,90,118,90,103,135,132,221,228,181,241,240,
157,142,27,55,196,225,98,227,74,94,107,218,154,78,47,165,61,95,19,163,77,136,225,117,99,77,108,82,209,200,127,148,
132,151,198,124,173,59,183,204,74,227,84,161,90,158,186,111,73,115,237,235,216,206,243,7,154,229,216,191,55,23,23,74,
92,113,187,135,174,46,242,143,169,181,204,103,126,10,247,179,173,164,169,142,120,184,135,181,219,122,125,182,90,214,45,39,
105,171,51,153,83,115,210,156,124,38,26,162,156,56,211,248,247,216,210,168,194,170,163,221,241,59,125,239,198,235,124,49,
48,123,25,213,98,114,92,69,61,114,139,52,159,73,43,127,1,214,91,213,84,248,78,170,120,26,145,250,166,9,34,115,
120,141,199,114,217,25,92,225,212,162,227,180,160,133,238,60,13,188,139,45,36,141,10,132,165,192,79,131,63,139,128,3,
188,217,60,34,50,241,73,112,149,49,70,209,187,197,251,0,87,73,179,7,70,17,218,202,120,131,131,125,42,235,53,61,
21,177,17,125,182,22,65,126,32,85,35,214,71,161,12,117,18,20,51,69,193,237,10,25,167,198,72,96,60,18,230,74,
154,100,136,137,83,72,201,81,39,170,42,105,25,42,44,176,136,158,74,105,25,170,44,176,136,158,74,105,25,170,12,176,
132,246,40,228,109,141,6,100,16,19,181,150,58,102,229,134,50,178,154,231,130,193,212,57,16,194,54,109,69,70,93,248,
43,84,170,156,250,88,22,248,13,150,209,56,126,10,212,235,35,157,12,186,75,93,141,220,51,17,161,192,152,113,250,152,
25,81,60,100,182,130,7,252,87,73,253,97,238,31,251,220,139,93,9,213,151,130,142,174,55,205,196,35,139,195,101,244,
30,99,90,58,82,90,169,69,236,114,225,155,230,92,31,169,228,107,170,241,12,99,23,155,17,196,42,100,168,169,157,218,
228,145,230,228,159,216,59,7,32,187,136,66,48,138,140,86,163,230,152,156,69,92,77,89,86,173,43,202,90,219,58,249,
119,1,198,243,14,59,6,11,151,176,106,236,91,16,152,218,58,74,40,29,52,143,54,190,205,104,236,28,78,203,35,77,
236,126,139,193,61,201,29,42,73,144,177,188,209,224,52,178,203,134,203,162,154,130,9,131,159,90,216,193,53,14,101,192,
190,146,12,109,3,119,188,58,222,40,4,172,52,207,178,251,157,186,42,204,120,189,45,46,97,155,0,20,152,75,245,53,
179,214,61,172,113,115,73,107,155,213,92,188,16,224,65,14,0,130,22,169,194,79,97,203,165,90,16,250,71,219,179,31,
185,187,4,205,51,50,76,71,23,125,44,65,237,116,145,209,211,182,239,104,55,45,212,227,181,198,215,2,251,171,26,118,
218,201,83,22,158,168,163,230,217,135,220,49,209,213,118,100,146,186,159,56,102,60,63,15,124,96,10,24,89,12,133,174,
249,66,71,139,145,220,69,239,189,214,205,20,113,124,36,143,13,152,189,192,56,44,244,196,229,126,147,177,24,39,222,205,
197,176,232,228,99,187,6,168,156,210,61,5,44,28,228,126,86,233,39,161,254,146,58,7,204,177,67,155,240,200,167,195,
107,181,71,21,101,43,250,218,58,230,142,45,14,176,45,120,27,233,112,14,28,109,101,163,19,134,141,104,219,99,91,31,
19,59,124,151,58,171,150,214,114,75,74,18,213,56,61,146,143,19,231,226,123,83,57,56,123,33,170,34,8,164,50,177,
204,235,96,123,184,189,156,8,63,218,105,216,249,138,232,43,185,67,206,106,207,99,230,125,207,128,250,214,85,78,150,42,
212,105,75,74,45,105,65,189,174,60,41,255,0,52,30,169,115,89,151,159,8,146,228,134,149,140,49,72,223,136,200,166,
157,210,57,243,97,238,97,220,110,185,48,175,115,164,196,101,110,27,81,164,250,35,200,45,234,169,213,84,203,223,2,53,
223,74,69,238,62,149,182,53,14,13,92,19,92,6,187,169,201,220,11,173,158,16,225,60,35,49,186,18,57,44,212,141,
18,160,209,140,196,119,217,93,35,75,160,80,198,123,22,106,70,153,82,40,89,101,110,107,116,236,84,181,91,154,220,10,
150,171,115,7,2,186,85,185,142,136,211,96,151,26,32,132,185,52,72,210,123,21,185,139,139,35,74,183,49,209,26,84,
185,116,25,58,79,98,92,104,146,27,126,74,92,205,65,19,213,147,200,166,145,85,46,98,205,140,243,176,81,200,217,26,
77,109,50,2,35,109,172,47,218,177,218,110,77,83,91,12,50,61,207,59,146,66,205,36,142,53,73,202,123,89,104,92,
122,208,211,184,59,89,73,45,87,50,161,39,166,162,248,78,148,116,227,98,69,135,149,113,37,51,208,82,194,174,19,108,
83,70,198,135,61,237,104,227,117,169,212,111,82,59,24,224,233,193,105,73,164,140,110,168,164,143,155,158,65,236,217,100,
161,54,104,150,43,13,79,134,236,196,252,81,225,182,133,141,111,121,31,177,100,176,235,235,28,122,153,204,210,181,37,111,
223,17,163,45,68,146,187,84,146,57,231,251,70,235,145,24,40,236,71,81,95,21,58,174,245,36,219,231,40,28,73,22,
43,43,26,148,155,50,234,13,27,149,133,174,114,20,148,118,149,116,222,133,84,12,37,136,48,58,66,237,238,182,40,216,
225,206,166,145,93,75,43,26,220,202,23,93,83,91,147,100,18,173,140,27,34,229,82,92,143,34,18,228,161,73,221,67,
34,219,217,67,49,99,254,234,92,169,50,253,115,155,181,245,119,29,212,209,185,183,195,184,234,189,202,117,132,157,192,42,
232,154,188,43,225,5,227,142,159,165,91,17,212,92,68,106,29,135,210,150,49,211,68,107,238,86,196,211,35,81,60,18,
196,211,185,5,199,181,91,24,185,21,67,27,132,32,84,130,232,66,46,168,184,230,128,142,104,66,80,4,4,115,186,2,
124,200,8,64,16,18,16,16,128,32,8,6,232,2,1,116,1,1,62,116,4,32,8,2,1,186,0,128,157,187,16,4,
4,32,8,2,0,128,158,92,16,16,128,32,37,0,186,22,228,168,81,116,176,184,189,148,177,146,149,133,210,196,185,55,
67,45,33,125,208,92,144,235,110,134,81,149,139,135,108,177,177,181,76,159,58,2,44,134,54,42,118,42,152,189,68,89,
83,22,136,66,15,34,2,124,168,82,121,40,84,201,191,106,134,105,147,116,46,145,0,155,161,20,153,144,72,241,193,196,
41,162,141,209,169,37,177,150,18,29,141,202,199,68,205,85,107,132,25,77,249,166,136,240,207,132,176,148,142,5,77,19,
53,89,173,134,122,106,202,138,105,186,218,121,159,19,251,88,108,181,212,165,25,171,73,93,28,204,46,62,182,26,126,18,
140,220,95,51,183,254,78,155,51,29,104,96,100,226,57,7,107,217,236,92,89,96,41,222,241,212,119,244,247,89,138,81,
209,173,105,46,117,221,98,237,197,99,126,239,165,181,248,24,228,32,122,13,214,47,12,214,199,216,110,142,117,9,235,149,
61,188,82,126,230,154,49,205,85,79,35,108,35,124,102,253,199,246,44,227,78,75,134,231,30,190,50,133,69,101,22,186,
187,141,103,117,78,248,178,56,30,119,104,246,173,138,235,128,224,201,211,151,209,147,234,95,6,97,115,8,248,142,191,127,
5,177,62,51,139,56,53,244,89,133,205,127,101,214,105,163,139,40,200,161,105,236,89,92,212,224,200,210,111,192,165,204,
92,89,82,21,49,104,144,223,253,217,46,85,27,150,13,61,138,92,205,65,151,0,118,44,91,55,70,40,184,140,44,91,
54,198,154,102,86,176,217,96,217,200,132,25,147,171,60,127,98,198,230,229,77,153,89,22,235,23,35,145,10,55,50,8,
79,98,195,76,228,44,61,205,136,233,110,120,45,114,168,115,105,96,244,141,182,80,94,214,11,75,172,115,233,229,183,54,
225,195,3,156,54,62,133,162,88,131,179,161,148,166,206,132,24,81,39,226,158,229,199,158,36,238,176,249,43,124,6,158,
63,124,59,12,99,45,166,74,135,117,96,142,33,160,93,199,209,183,157,111,192,255,0,22,165,248,23,237,29,94,234,91,
203,112,106,59,37,81,232,174,100,181,201,245,106,245,158,18,182,182,74,234,205,100,217,140,26,24,209,193,161,122,42,84,
149,56,216,248,214,99,143,158,50,174,147,216,181,37,196,141,202,40,192,0,158,43,97,193,63,108,251,128,93,143,213,103,
140,205,36,243,205,38,1,133,208,182,56,163,115,222,25,21,76,242,95,197,104,33,164,150,49,196,151,7,27,1,107,111,
122,140,89,251,91,164,12,221,75,146,58,40,204,121,190,99,104,112,156,54,122,203,54,192,151,49,132,181,162,251,92,187,
72,29,229,82,31,14,247,47,116,161,144,240,254,139,242,190,65,168,207,12,198,51,173,115,95,44,248,109,44,222,27,213,
60,151,74,243,170,38,8,227,104,187,158,226,77,238,78,162,74,6,207,209,213,21,178,105,119,86,221,102,199,75,111,109,
71,144,191,43,168,83,241,6,103,247,111,101,188,147,210,62,97,195,155,208,201,135,25,240,195,6,43,83,14,51,11,205,
68,176,253,236,94,72,227,33,250,64,32,111,182,234,144,250,191,67,222,233,140,3,166,102,212,210,224,25,71,24,162,196,
40,157,27,171,162,169,158,19,21,60,15,184,235,186,205,139,192,112,13,208,27,168,151,14,87,32,83,111,221,5,133,225,
121,171,220,209,157,176,252,96,245,177,193,134,205,137,65,36,182,251,196,240,52,201,27,155,97,226,218,197,189,164,61,192,
222,232,67,249,107,131,215,212,209,213,176,65,241,162,119,95,19,79,2,109,227,55,200,225,113,230,92,12,102,30,19,139,
210,216,245,63,131,245,51,213,238,107,55,175,133,171,24,210,119,148,30,156,87,58,250,81,232,148,117,116,216,247,238,199,
168,167,164,100,204,162,46,107,219,168,94,94,31,66,243,43,5,82,50,113,114,217,204,125,198,91,166,194,215,163,26,176,
163,117,37,127,165,250,112,28,186,140,86,141,192,159,123,153,127,237,74,239,216,185,144,195,77,125,110,196,121,220,86,117,
134,150,191,0,189,169,124,44,114,42,113,86,2,116,81,66,60,174,113,253,171,155,79,12,222,217,62,195,204,98,243,168,
71,232,81,143,92,159,196,251,55,64,222,231,12,111,167,122,74,188,82,28,215,130,96,152,109,36,162,41,89,171,194,107,
9,39,136,129,174,5,141,59,128,231,145,114,54,186,231,210,195,43,107,103,145,199,103,117,37,38,163,20,143,149,244,149,
129,96,249,51,165,124,123,44,101,204,192,113,234,12,50,173,212,140,196,29,8,139,174,115,54,127,138,9,22,15,212,219,
131,99,107,172,167,74,41,216,215,134,204,42,202,58,76,243,113,213,66,99,251,237,35,100,119,111,88,90,184,242,167,43,
234,149,189,71,107,71,29,73,199,248,148,148,159,245,52,73,174,166,0,143,0,103,119,223,92,158,6,124,174,196,87,152,
225,210,183,128,94,212,140,46,172,128,240,162,96,253,55,123,86,197,74,92,175,113,197,158,97,73,236,162,189,169,119,152,
157,84,203,109,75,16,243,187,218,178,84,223,43,220,113,231,141,133,181,82,93,111,188,194,106,47,194,40,135,152,159,218,
179,80,231,56,210,197,95,100,23,239,214,81,211,31,146,193,228,106,201,64,215,42,237,240,46,162,189,105,236,30,133,116,
77,94,25,145,214,30,239,66,182,35,170,202,153,29,195,246,43,162,140,37,89,163,235,61,21,123,157,186,87,233,121,130,
179,44,101,211,6,15,114,31,140,226,78,240,106,70,219,137,15,34,242,91,158,128,123,236,174,129,173,226,109,192,125,175,
22,247,38,116,61,209,190,88,160,197,122,95,233,234,58,67,136,180,190,140,96,180,93,100,115,181,182,212,99,113,15,50,
1,113,184,0,110,178,209,70,167,86,77,156,67,238,103,232,203,164,44,155,137,226,158,231,238,150,38,204,216,182,25,19,
165,159,4,197,233,60,30,121,64,23,26,13,154,65,54,32,18,210,210,108,46,9,83,65,51,37,94,81,122,207,203,79,
126,135,150,190,59,56,108,65,216,143,40,88,104,88,228,71,16,159,0,19,16,118,104,83,68,216,171,241,34,122,215,17,
203,208,166,138,51,240,210,42,101,125,246,114,170,40,194,85,165,125,76,198,233,11,136,185,89,40,156,122,149,155,218,126,
135,232,107,160,220,169,152,122,3,206,93,44,244,163,136,226,56,94,95,195,169,223,22,24,234,23,181,146,79,59,45,169,
192,56,16,241,169,204,136,55,155,158,119,241,86,106,40,211,42,173,159,159,67,216,217,1,0,118,173,114,139,57,148,107,
70,233,155,46,173,119,6,13,43,74,165,198,118,82,204,30,200,171,24,157,43,221,185,117,214,74,41,28,121,87,156,181,
182,99,46,221,103,99,67,150,178,11,138,88,57,48,221,202,50,71,89,114,237,59,0,165,174,103,165,163,176,196,94,86,
73,26,101,54,80,184,172,172,106,115,97,12,110,71,4,35,101,110,178,177,139,100,93,12,110,55,64,79,4,45,137,3,
181,75,153,36,88,89,67,52,78,160,18,198,78,73,21,46,39,130,169,24,57,54,84,170,107,34,232,75,139,161,46,46,
130,228,32,108,42,75,139,165,137,112,132,185,23,84,92,92,160,184,64,16,131,138,0,128,132,4,160,8,7,157,0,250,
16,16,128,32,28,208,4,1,1,60,144,16,128,110,128,115,64,16,4,1,0,64,16,4,2,200,9,182,202,22,194,200,
44,44,85,22,22,40,44,197,187,138,151,26,44,88,246,20,184,209,100,233,119,97,244,37,203,160,248,134,135,124,147,232,
75,151,193,203,136,117,111,249,14,244,38,146,47,130,159,17,61,84,159,213,187,208,84,210,69,240,51,228,190,162,122,153,
120,245,82,124,210,154,113,227,50,88,122,156,151,212,201,234,38,254,166,79,154,84,211,143,25,124,90,175,33,245,49,224,
245,4,237,4,159,52,167,132,143,24,241,74,207,234,62,166,88,82,213,31,230,242,252,194,167,132,135,25,146,193,226,31,
249,111,169,147,224,149,127,138,205,243,10,120,88,113,163,47,17,196,250,41,117,62,226,69,21,105,225,73,81,234,221,236,
83,195,83,229,46,179,53,151,98,222,202,82,246,95,113,111,123,235,255,0,18,169,245,78,246,44,124,53,62,82,235,51,
242,102,51,208,203,217,125,196,140,59,17,252,66,170,223,221,59,216,158,30,151,41,117,163,37,149,227,189,4,253,151,220,
101,24,94,43,125,176,202,194,63,185,119,177,99,227,20,121,107,173,27,214,77,152,240,97,167,236,75,184,184,194,49,130,
63,138,171,109,253,203,189,139,7,138,161,203,93,104,221,28,139,52,183,248,105,251,18,238,36,224,216,195,173,255,0,9,
172,245,46,246,39,141,208,229,174,180,87,144,102,143,253,44,253,137,119,15,120,113,179,253,19,91,234,138,120,237,14,90,
235,47,201,172,217,255,0,165,169,236,178,223,115,216,237,143,252,34,179,207,17,83,199,176,254,145,117,153,124,150,206,62,
201,63,101,146,50,222,60,238,24,69,87,204,83,199,240,203,235,163,40,238,75,57,150,204,44,250,139,12,177,152,9,254,
40,169,249,170,60,199,13,233,17,177,110,59,59,123,48,179,234,253,75,12,169,152,143,244,69,71,160,123,84,242,150,23,
150,141,139,113,89,227,255,0,75,46,206,242,227,41,102,50,63,138,103,244,183,218,167,148,240,188,181,218,108,91,135,207,
95,250,89,118,119,146,50,134,101,113,219,9,155,206,230,143,218,167,149,48,171,235,174,222,227,40,238,19,62,150,204,44,
186,227,222,100,110,76,204,206,225,132,201,231,123,61,171,7,154,225,23,215,247,247,27,163,189,254,232,30,165,133,125,113,
252,198,65,146,51,65,31,197,110,245,140,246,172,124,175,132,229,246,51,122,222,235,116,47,253,51,246,163,222,88,100,108,
208,127,163,63,251,173,246,169,229,140,34,250,253,140,205,111,111,186,39,254,155,239,71,188,176,200,121,164,255,0,70,129,
254,43,125,170,121,103,9,203,236,102,197,189,166,232,159,250,127,189,30,242,70,65,205,55,254,47,103,174,111,181,71,157,
97,57,125,140,201,111,101,186,47,64,189,184,247,153,6,64,205,64,127,0,143,215,181,79,45,97,57,93,140,216,183,178,
221,18,255,0,33,123,113,39,238,7,52,158,52,80,143,241,218,167,150,112,156,167,212,204,214,246,91,162,123,104,199,219,
137,154,60,131,154,25,184,166,167,183,97,168,22,90,229,157,97,31,11,234,57,84,183,179,221,20,54,83,143,182,140,191,
112,217,152,241,165,167,29,222,16,61,139,31,44,97,57,79,168,228,252,219,238,129,237,165,31,109,119,3,144,115,33,31,
193,233,135,253,224,123,20,242,214,23,141,245,7,189,150,122,254,164,61,181,220,84,244,125,153,9,217,148,158,191,253,150,
75,60,194,241,190,163,9,111,91,159,63,171,15,111,244,44,58,61,204,131,136,164,245,255,0,236,167,151,48,188,253,70,
75,122,220,249,109,208,246,255,0,66,227,163,236,198,44,47,70,7,247,223,236,177,242,222,23,159,171,245,54,45,235,179,
221,151,135,181,255,0,196,30,143,51,17,226,104,173,253,241,251,42,249,115,12,184,250,191,82,189,235,51,199,183,193,251,
95,252,71,193,206,63,242,168,125,105,251,41,229,220,55,63,87,234,22,245,57,215,29,63,105,254,82,71,71,24,247,245,
148,35,252,83,236,81,231,216,126,126,175,212,202,59,211,231,60,170,126,211,252,166,65,209,214,58,1,251,237,15,172,119,
217,88,188,247,15,196,250,191,83,114,222,167,57,95,90,159,180,255,0,41,118,244,117,141,142,51,80,122,199,125,149,139,
207,112,252,79,179,188,217,29,234,179,126,93,62,185,126,82,195,163,220,104,127,45,67,243,221,246,84,242,229,14,39,217,
222,108,91,214,102,203,235,211,235,151,229,50,51,163,252,96,31,225,20,63,61,223,101,96,243,186,28,79,179,188,223,13,
235,243,69,245,233,245,203,242,153,6,66,197,129,254,17,67,243,157,246,86,47,58,163,196,251,59,205,209,222,207,51,95,
230,83,235,151,229,51,71,145,49,65,198,162,135,231,59,236,172,37,156,82,226,125,157,231,38,158,247,57,132,118,206,159,
92,191,41,176,220,143,94,45,122,138,63,51,157,236,90,222,111,79,137,246,119,156,184,111,125,140,91,103,15,189,249,77,
184,114,125,67,62,61,69,63,155,87,177,105,158,105,23,177,51,177,163,184,106,240,250,83,143,111,113,182,204,177,167,99,
60,67,190,206,63,177,105,121,130,124,7,101,13,200,206,43,233,46,211,114,12,2,48,124,122,168,135,145,174,63,177,106,
150,46,231,58,150,231,229,79,106,70,241,195,41,169,225,116,174,173,138,205,4,146,88,225,97,232,90,124,43,147,178,59,
40,224,213,24,185,201,89,45,109,159,34,206,56,220,88,142,43,35,169,175,212,193,16,138,50,69,181,23,27,184,219,191,
111,66,246,25,94,17,209,166,148,182,183,119,234,216,126,116,221,246,232,105,230,88,185,186,31,66,156,84,99,206,219,188,
159,175,87,169,30,78,32,9,186,238,207,151,220,234,83,73,213,217,2,103,244,167,220,137,129,199,146,253,205,248,117,109,
76,77,142,191,49,76,252,98,99,125,250,167,125,238,156,31,240,217,171,244,208,143,89,192,247,114,116,132,48,222,128,112,
252,157,71,85,166,167,50,87,129,43,3,136,38,154,158,210,62,253,160,200,232,135,153,91,145,31,44,247,6,101,89,95,
157,51,86,125,170,1,205,195,169,35,194,233,28,241,114,37,157,218,222,91,216,68,113,216,254,122,151,45,172,126,198,233,
11,63,140,135,209,70,98,206,115,61,131,222,170,9,42,34,107,205,131,230,182,152,89,229,50,57,129,10,127,38,114,174,
73,206,189,39,103,55,97,89,111,5,170,198,49,41,158,233,167,123,54,100,87,36,186,73,100,54,108,109,185,55,46,33,
82,92,254,135,244,17,209,14,17,208,174,70,158,136,214,69,136,230,44,76,49,248,173,124,36,245,94,45,203,32,134,251,
245,109,185,241,136,187,220,73,216,0,19,96,103,146,247,89,244,153,71,149,58,16,159,42,211,84,198,236,103,52,48,211,
71,8,117,221,21,24,112,50,204,71,99,139,68,109,237,187,254,74,16,254,122,67,83,36,53,49,201,242,28,10,194,164,
84,226,226,114,48,149,222,30,180,106,199,106,104,238,83,215,152,93,53,46,250,67,137,111,117,247,93,108,232,233,90,103,
182,194,230,126,5,212,195,240,94,235,215,172,164,181,154,142,252,86,81,165,99,69,108,118,150,211,88,204,215,155,23,1,
222,86,232,193,157,117,108,76,90,119,63,102,101,218,169,61,204,254,225,73,243,27,29,224,217,219,59,184,58,155,148,144,
7,198,122,174,255,0,189,66,93,41,254,220,204,11,150,181,43,29,4,252,246,218,63,19,186,73,53,248,228,184,157,238,
119,39,191,189,97,40,220,221,74,174,130,177,145,174,36,88,27,221,107,113,177,203,133,100,214,166,86,77,109,0,145,179,
133,193,237,89,36,107,149,94,34,4,83,186,19,55,85,39,86,13,139,244,157,55,236,191,5,150,137,167,195,38,236,200,
154,57,99,137,146,62,55,134,72,46,199,22,144,28,59,65,231,230,69,18,74,170,49,52,60,196,100,12,118,128,108,77,
141,189,43,45,19,82,170,140,174,164,171,20,13,174,240,105,133,51,159,213,182,125,7,65,117,175,164,58,214,189,185,38,
136,117,19,216,108,80,96,120,214,41,75,87,85,135,97,53,213,144,81,179,173,170,150,158,157,242,54,157,159,41,229,160,
134,142,243,100,104,70,87,122,217,166,69,187,214,55,55,53,109,101,11,237,193,100,141,18,103,234,12,187,210,55,74,62,
233,238,148,240,78,143,95,137,203,128,100,154,104,35,53,184,70,12,231,65,4,52,112,181,173,126,178,219,25,28,253,154,
208,118,14,120,0,5,145,171,107,53,61,215,157,41,193,154,58,76,163,232,239,46,178,10,108,189,147,163,52,48,211,82,
128,34,240,139,1,38,144,54,211,24,107,98,31,152,227,205,77,102,74,215,179,61,183,185,47,44,75,209,142,73,204,254,
232,92,237,175,14,193,162,195,31,6,26,201,124,87,85,179,91,92,231,180,30,33,207,100,113,51,229,57,206,182,205,186,
171,80,147,190,179,242,6,35,36,245,184,180,245,213,12,209,53,76,174,153,237,210,64,14,115,139,136,3,206,163,45,52,
173,172,215,150,25,96,144,178,88,222,199,142,45,123,75,72,242,130,165,141,154,73,43,163,37,77,14,35,69,77,5,69,
93,21,68,16,212,55,92,50,75,19,152,217,91,218,210,69,156,60,138,232,152,120,86,97,111,142,46,177,104,216,164,158,
211,216,101,62,141,51,78,108,233,27,0,201,240,97,85,116,117,152,220,173,109,59,235,32,124,77,17,29,221,55,140,5,
216,214,135,56,145,200,43,27,152,84,113,224,63,64,123,175,51,142,21,150,112,76,183,238,126,201,100,67,131,229,250,104,
166,175,141,134,197,242,105,188,76,127,107,172,231,76,239,237,75,253,149,145,165,179,242,91,123,148,102,216,106,54,41,224,
158,170,178,42,104,26,95,44,175,12,107,71,50,77,150,169,202,48,139,156,182,35,153,133,161,91,19,90,20,40,171,202,
109,36,185,222,163,218,179,163,60,110,214,53,152,127,207,119,217,93,19,221,6,31,146,251,59,207,172,199,122,28,221,45,
117,105,245,203,242,135,116,103,142,14,21,52,7,244,221,246,81,110,131,15,196,251,59,200,247,162,206,56,42,83,235,151,
229,49,158,141,177,255,0,235,168,61,97,246,44,188,191,134,226,125,95,169,165,239,73,157,114,233,251,79,242,143,131,140,
192,7,199,161,63,226,159,98,121,123,13,207,213,250,143,154,124,237,112,211,246,159,113,140,244,117,152,183,3,192,207,248,
223,236,178,89,238,23,159,168,211,45,234,115,223,228,246,255,0,67,17,232,239,50,255,0,83,74,127,199,30,197,146,207,
112,156,111,168,209,45,234,183,65,200,135,182,187,138,158,142,243,61,246,166,167,63,227,181,101,229,220,39,27,234,53,61,
234,183,67,232,227,237,162,174,232,243,52,1,113,71,1,242,78,213,86,121,132,229,62,166,96,247,171,221,18,255,0,42,
62,220,74,158,143,179,79,226,81,122,246,171,229,188,31,41,245,51,7,189,110,232,189,10,246,227,222,84,228,12,211,249,
61,135,201,51,125,171,47,45,225,57,125,140,214,247,175,221,23,160,94,220,123,202,253,193,102,145,253,27,255,0,221,111,
181,95,45,96,249,125,140,195,230,203,116,107,253,63,222,143,121,71,100,124,208,210,65,194,94,124,146,48,254,213,86,113,
132,127,95,177,247,26,165,189,198,232,163,171,197,95,181,30,242,142,201,153,157,162,231,7,155,231,51,218,178,89,174,17,
255,0,152,187,123,141,82,222,255,0,116,17,219,132,151,92,127,49,143,238,71,50,19,252,81,63,165,190,213,151,148,240,
190,145,118,154,158,225,115,239,178,203,238,247,144,236,167,152,219,177,194,103,243,105,246,170,179,44,43,250,232,215,45,196,
231,177,212,240,178,236,239,49,253,203,230,0,127,138,170,61,3,218,178,242,142,27,150,141,79,113,185,218,219,133,151,103,
121,7,44,227,247,254,41,170,249,169,229,12,55,45,24,189,199,231,95,101,159,81,87,101,188,124,29,240,138,191,52,101,
100,177,248,103,254,98,235,53,75,114,121,204,118,225,103,236,148,57,123,29,31,209,21,158,168,171,227,216,127,72,186,205,
111,114,249,194,255,0,75,83,217,102,35,130,227,13,59,225,85,190,161,222,197,154,197,208,229,174,180,113,229,185,252,210,
59,112,181,61,137,119,21,247,167,21,252,153,89,234,93,236,87,198,104,242,215,90,48,242,30,101,246,105,251,18,238,42,
112,204,72,113,195,170,253,75,189,138,248,197,46,90,235,70,183,147,227,254,207,63,102,93,196,28,55,17,28,104,42,189,
83,189,138,248,197,46,82,235,68,121,70,57,109,161,63,101,247,15,123,171,249,208,212,250,167,123,19,195,211,229,46,180,
79,37,99,125,12,253,151,220,87,192,107,65,177,163,168,245,103,216,175,134,167,202,93,102,30,77,197,175,242,165,236,190,
224,104,171,6,230,146,127,86,125,137,225,161,202,93,100,242,126,43,209,75,217,125,197,124,22,164,127,54,155,230,21,124,
36,56,209,131,193,98,61,28,186,153,67,79,56,216,195,39,205,42,233,199,140,193,225,107,45,176,125,76,131,12,163,140,
111,249,165,93,53,198,79,1,83,134,47,169,131,20,131,139,29,232,41,164,136,232,205,109,79,168,141,14,249,39,208,173,
209,143,131,151,16,210,238,195,232,75,161,160,248,134,146,57,20,185,52,89,4,27,240,66,89,139,20,22,99,146,164,176,
40,8,64,16,4,1,0,64,56,148,1,1,109,71,176,41,99,61,54,72,144,246,55,208,166,137,124,43,92,4,137,157,
242,91,232,77,20,100,171,181,192,137,19,184,126,11,61,10,104,35,37,137,146,224,93,69,133,75,198,250,89,243,84,240,
104,205,98,230,184,23,81,34,173,255,0,34,63,66,120,37,198,100,177,211,226,93,69,188,54,65,183,87,23,205,83,192,
174,51,63,40,77,125,85,212,72,175,148,127,39,23,205,83,192,71,140,201,102,117,23,213,93,69,198,37,48,225,28,63,
53,99,226,241,227,102,197,155,213,95,86,61,68,251,233,63,40,225,249,169,226,209,227,102,94,90,173,201,143,81,113,140,
79,253,84,31,52,251,86,62,43,30,54,108,89,245,101,245,99,213,250,146,49,170,129,252,148,30,130,158,41,30,54,100,
183,65,93,125,88,245,126,165,189,253,170,31,201,65,232,62,213,143,137,195,141,155,22,232,241,11,234,199,171,245,44,51,
5,80,254,70,15,65,246,168,240,48,227,102,113,221,62,34,63,82,61,189,229,198,98,170,191,239,48,122,15,181,79,16,
135,27,54,45,213,226,87,212,143,111,121,127,186,154,223,234,32,255,0,55,181,99,228,234,124,108,221,242,203,23,200,143,
111,121,97,154,235,135,242,16,127,155,218,163,203,105,241,179,98,221,182,49,125,72,246,247,150,25,182,183,157,60,39,206,
239,106,199,201,148,248,223,97,154,221,198,51,134,17,251,221,229,254,236,43,127,22,131,231,59,218,167,146,233,241,190,195,
103,203,204,95,163,143,92,187,201,25,198,184,31,224,208,252,231,123,84,242,85,62,55,216,100,183,123,140,95,229,199,174,
93,228,253,216,214,222,254,11,23,206,119,181,60,149,14,83,236,47,203,220,87,163,143,92,187,201,251,178,171,183,240,56,
190,123,189,170,121,42,28,167,216,103,242,251,19,232,163,215,46,242,195,58,84,1,99,67,17,239,235,29,237,81,229,49,
229,62,164,103,29,240,107,165,103,69,123,82,239,3,58,84,126,35,23,172,114,121,38,60,174,196,85,190,13,127,66,189,
169,22,25,218,127,201,241,122,215,41,228,152,242,187,17,151,206,21,111,64,189,169,19,247,109,40,254,141,143,214,185,79,
36,46,95,98,50,91,225,212,95,233,215,181,34,195,60,75,123,156,54,35,228,149,202,121,29,114,251,12,214,248,213,47,
119,135,94,211,238,46,51,220,150,183,189,113,250,227,236,83,200,235,151,216,109,91,228,205,127,166,94,211,238,36,103,183,
223,124,45,158,184,251,20,242,50,229,246,25,45,242,167,195,134,94,219,238,44,220,249,99,190,18,223,52,199,216,163,201,
191,159,176,217,29,242,236,245,225,87,180,251,139,12,252,219,239,132,255,0,247,255,0,217,79,34,190,95,97,154,223,50,
60,56,95,191,250,25,6,127,132,127,68,59,215,255,0,178,193,228,143,210,118,126,166,229,190,117,53,254,151,239,254,133,
190,16,161,231,132,63,215,143,98,158,67,151,164,236,253,77,139,125,42,92,56,87,237,255,0,241,50,55,164,72,5,255,
0,225,18,122,241,236,88,188,138,94,147,179,245,55,71,125,90,43,253,43,246,215,229,44,58,70,167,7,248,162,79,94,
61,138,121,10,94,147,179,245,54,71,125,122,9,235,194,191,109,126,82,227,164,138,96,127,137,229,245,227,236,172,124,131,
63,73,217,250,155,86,251,88,117,254,145,251,107,242,153,71,73,148,128,127,19,77,235,219,246,86,31,39,231,233,23,87,
234,111,91,239,225,151,250,73,123,107,242,151,111,74,20,96,111,131,79,235,219,236,88,189,207,79,210,46,167,222,111,142,
252,152,85,183,9,47,109,126,83,35,122,82,162,31,208,213,30,185,190,197,30,231,106,122,69,212,205,209,223,159,8,191,
210,75,219,143,113,97,210,165,7,60,30,167,214,183,216,177,249,57,83,210,46,166,103,243,211,131,251,44,189,168,247,25,
7,74,184,96,227,132,213,252,246,169,242,110,175,45,118,155,22,253,56,14,28,52,250,226,79,194,166,20,127,162,235,7,
233,53,79,147,149,185,107,180,205,111,211,151,112,225,167,215,18,71,74,120,71,60,54,183,210,223,106,159,39,43,114,215,
105,154,223,163,45,251,60,254,239,121,63,10,120,49,31,197,213,195,230,251,83,228,229,126,90,237,42,223,163,44,183,248,
122,159,119,188,179,122,82,193,79,198,161,174,30,64,211,251,86,47,115,149,248,36,187,77,145,223,163,42,127,74,133,79,
187,222,91,225,79,2,189,188,14,191,230,183,237,41,242,115,17,202,93,189,198,127,60,249,63,161,169,213,31,204,72,233,
75,0,231,71,136,124,198,253,165,62,78,98,57,75,183,184,201,111,207,147,122,42,157,81,252,196,252,41,96,7,249,174,
33,243,27,246,147,228,230,35,148,187,123,139,243,205,147,122,42,157,81,252,192,116,159,128,126,43,136,122,182,253,164,249,
59,137,229,71,173,247,21,111,201,146,250,42,190,204,127,49,97,210,126,94,60,96,196,71,248,77,251,74,61,206,226,120,
227,214,251,140,227,191,38,72,246,211,169,236,199,243,22,29,38,229,211,198,28,67,213,55,237,41,242,123,21,198,186,255,
0,67,98,223,135,35,127,82,167,178,191,49,35,164,220,185,253,85,127,169,31,105,79,147,216,174,53,215,250,23,231,131,
34,228,212,246,87,230,39,225,51,45,252,138,239,82,61,169,242,127,21,198,186,255,0,67,47,157,252,139,147,83,217,95,
152,176,233,43,45,145,194,180,127,129,254,234,60,131,21,205,214,100,183,220,200,95,5,79,99,245,39,225,31,45,219,249,
233,255,0,3,253,211,200,24,174,110,179,47,157,188,139,138,167,177,250,146,58,70,203,100,113,172,245,7,218,177,121,14,
43,155,172,201,111,177,145,62,95,177,250,146,122,68,203,159,42,175,212,31,106,121,7,21,205,214,95,157,108,139,142,126,
195,239,44,58,68,203,159,42,175,212,31,106,158,66,196,243,117,149,111,171,145,241,207,216,125,227,225,7,47,30,15,171,
245,5,60,135,137,230,235,51,249,210,200,223,12,253,134,101,143,61,229,215,31,223,234,71,150,7,44,30,75,137,92,11,
172,221,13,242,242,57,125,105,123,12,206,51,174,92,119,26,169,199,248,14,88,249,35,18,184,59,81,190,59,225,228,178,
255,0,49,251,18,238,40,236,233,151,154,124,90,185,15,248,46,246,39,146,113,47,234,246,162,203,124,28,145,127,154,253,
153,119,30,123,51,103,8,171,104,133,22,28,231,152,159,188,175,115,75,110,57,52,46,207,47,202,221,41,105,213,219,192,
120,141,215,238,242,150,54,135,138,224,27,209,127,73,181,107,241,37,126,14,62,163,231,149,242,117,173,157,195,156,160,125,
11,210,209,142,141,151,49,241,12,202,175,133,85,37,252,203,220,106,70,8,28,87,36,232,207,65,149,48,42,236,215,156,
240,156,173,135,219,194,177,90,200,168,98,46,224,29,35,195,110,123,133,201,62,68,7,245,62,25,240,204,50,138,28,51,
12,13,138,134,134,22,82,211,49,162,192,69,27,67,25,111,51,65,243,160,185,248,247,221,13,129,231,174,153,253,209,243,
229,220,145,132,84,226,212,217,90,142,28,54,105,26,246,69,4,21,15,213,44,161,210,60,134,131,168,145,107,223,239,103,
109,144,183,226,63,69,244,11,148,170,58,44,232,58,131,44,226,210,81,183,23,146,166,162,187,16,240,105,58,230,153,94,
224,214,0,246,236,64,141,140,28,247,39,116,69,122,245,158,167,53,81,96,57,235,43,12,189,155,176,231,214,225,142,168,
142,166,106,17,82,248,227,157,209,220,177,178,150,88,189,129,196,59,77,197,203,91,126,22,84,150,51,81,183,4,203,153,
109,152,86,17,65,71,132,97,116,237,251,221,21,12,29,91,0,29,140,104,187,206,252,78,163,186,3,226,157,43,123,163,
242,142,70,163,173,195,41,89,38,45,143,52,232,138,130,25,131,88,195,199,93,67,216,73,99,127,229,131,173,220,244,14,
38,46,126,33,205,121,199,48,231,172,221,87,153,115,62,33,37,118,33,82,70,185,92,0,13,104,22,107,24,209,179,24,
209,96,26,54,1,64,142,57,12,208,226,72,224,129,235,55,241,40,141,38,44,232,205,174,99,99,182,239,104,43,129,135,
151,132,167,126,119,239,61,110,111,69,225,113,142,15,147,23,215,20,205,39,72,73,217,114,20,78,166,117,110,125,55,160,
30,141,135,73,221,52,208,97,117,209,23,224,212,95,241,12,76,240,213,3,28,45,21,251,100,121,108,99,243,137,228,182,
37,100,112,165,39,39,180,247,221,44,230,44,75,221,5,238,176,195,114,86,13,83,175,6,165,168,56,101,44,145,109,28,
108,107,181,85,84,129,192,52,6,186,223,217,141,138,173,154,205,82,119,149,145,247,78,149,112,92,139,140,244,137,145,112,
60,83,46,83,205,131,96,109,102,27,128,229,198,53,176,201,141,86,63,71,139,35,192,212,218,58,104,153,27,165,121,248,
207,115,218,46,117,44,145,140,182,151,233,115,43,100,92,197,210,110,90,197,243,14,91,163,168,195,240,200,153,132,96,152,
6,28,198,83,75,152,235,229,126,166,211,157,0,117,116,144,55,73,123,185,107,45,28,193,182,68,62,113,238,204,199,48,
108,83,52,228,142,140,114,206,11,66,252,75,15,135,95,85,135,83,182,49,25,159,75,33,166,140,52,11,52,233,47,13,
254,219,79,18,84,218,71,116,207,121,158,170,178,15,64,126,229,12,191,209,222,63,79,30,53,83,36,205,172,147,2,100,
186,98,197,235,24,117,73,37,75,134,254,10,201,116,220,13,223,213,177,131,109,74,34,200,242,189,42,230,220,67,55,127,
240,243,162,199,58,69,195,176,168,113,186,202,200,101,193,97,162,163,101,51,105,216,233,143,84,216,152,62,40,48,50,82,
64,226,210,194,119,221,81,192,122,41,176,60,139,208,215,184,159,13,203,189,32,107,150,158,178,170,44,75,22,194,233,116,
182,163,23,172,32,74,40,154,254,49,177,186,97,18,60,112,108,100,113,122,17,163,207,213,102,248,61,209,89,99,40,116,
61,131,28,39,15,194,105,139,113,220,199,46,7,68,105,233,112,184,90,75,96,161,166,15,248,210,129,32,107,164,224,94,
111,184,105,64,145,177,149,250,119,107,122,117,203,189,16,244,39,131,97,216,78,71,164,168,124,117,179,199,0,123,171,227,
141,142,51,75,175,141,172,211,103,155,185,231,114,64,33,168,85,182,199,230,46,157,41,240,170,31,116,62,109,166,193,41,
161,166,162,110,32,237,48,192,0,99,30,90,211,32,104,27,1,172,187,97,195,130,141,92,202,50,179,60,4,48,50,122,
136,227,116,204,136,57,192,25,36,190,150,130,120,155,2,108,56,236,20,76,206,81,186,185,251,215,161,190,143,226,232,119,
161,236,78,111,186,156,6,151,51,99,204,235,27,140,61,255,0,185,160,102,155,211,134,117,154,28,251,7,25,72,176,58,
139,1,217,171,51,85,172,124,146,143,46,123,154,186,44,196,29,139,103,92,225,85,210,86,53,11,186,214,225,116,112,129,
78,247,222,247,147,75,136,126,251,157,114,91,181,174,224,132,212,102,61,37,230,127,117,63,77,216,6,82,196,225,102,15,
145,232,37,21,179,97,52,174,241,25,79,8,241,159,43,128,1,207,34,209,180,0,26,221,118,104,28,224,90,207,178,244,
143,210,215,71,88,31,186,87,2,131,21,24,21,86,55,75,27,97,150,183,22,143,85,22,92,166,183,89,33,107,24,47,
45,100,128,52,54,255,0,16,8,218,55,37,81,176,241,177,214,100,188,213,143,230,127,117,87,73,56,96,171,192,169,229,
20,89,99,5,154,48,77,91,97,251,212,82,202,210,44,247,185,192,134,135,92,2,36,115,129,17,128,67,156,140,35,164,
140,193,211,103,185,155,165,60,91,164,106,108,48,224,180,177,187,222,136,163,167,13,240,41,25,11,164,179,28,119,58,93,
212,13,92,110,242,56,27,40,47,116,121,62,141,114,206,88,232,43,161,138,110,154,186,64,193,96,197,243,70,39,167,238,
119,5,169,104,45,139,80,212,201,28,210,44,30,91,227,151,16,116,48,182,222,51,197,169,15,175,116,119,211,70,119,159,
160,140,115,166,62,151,106,232,107,33,167,116,149,24,5,32,163,142,23,66,205,38,34,216,157,109,65,147,72,91,30,228,
146,214,56,220,160,63,4,230,44,107,18,204,185,159,16,204,24,205,75,234,177,26,250,135,212,212,204,227,114,249,30,226,
226,124,151,59,119,89,98,217,178,49,213,172,229,141,138,21,106,61,78,76,196,112,92,39,23,56,142,44,102,115,227,22,
129,145,199,168,2,120,184,239,217,176,242,174,163,53,161,94,189,63,5,70,214,123,117,246,31,65,220,14,107,149,101,88,
215,143,204,156,156,162,173,4,163,125,111,108,158,190,5,169,116,220,247,142,233,27,45,142,6,175,212,31,106,243,171,33,
197,62,46,179,236,175,125,156,133,114,253,143,212,168,233,31,45,223,227,86,122,143,247,87,200,56,174,110,178,45,246,114,
47,231,246,63,80,122,73,203,99,240,107,79,146,17,237,79,32,98,185,186,255,0,66,61,247,50,21,193,83,217,253,74,
59,164,220,187,99,104,171,205,191,228,143,180,178,91,158,197,113,174,191,208,213,45,248,50,53,178,21,61,149,249,138,124,
39,101,219,254,241,136,122,166,253,165,126,79,98,120,215,95,232,107,249,226,200,253,29,79,102,63,152,131,210,134,95,28,
41,113,3,254,27,126,210,171,115,184,158,84,122,223,113,139,223,151,37,91,41,84,246,99,249,136,61,41,96,60,168,235,
207,232,55,237,43,242,115,17,202,93,189,198,15,126,108,159,130,141,78,168,254,98,167,165,44,19,149,13,113,253,22,251,
85,249,57,136,229,46,211,7,191,62,83,193,66,167,84,123,202,30,148,176,123,109,135,86,159,154,63,106,171,115,149,249,
107,180,215,45,250,50,190,12,61,79,187,222,87,225,83,11,7,108,42,178,223,156,213,151,201,202,188,181,218,106,123,244,
101,252,24,105,245,196,163,186,85,195,127,7,8,170,243,200,208,170,220,229,94,90,237,53,203,126,156,15,6,22,125,113,
49,187,165,26,7,127,68,84,250,214,251,22,75,115,181,61,34,234,102,169,111,205,130,127,233,37,237,71,184,194,254,147,
40,93,253,17,81,235,155,236,89,173,207,212,95,230,46,167,222,113,103,190,254,14,95,233,101,237,199,242,152,207,73,20,
86,219,8,158,255,0,223,55,216,179,89,12,253,34,234,125,230,137,111,181,132,107,86,22,94,220,127,41,137,221,34,82,
147,252,83,55,175,30,197,146,200,167,203,93,95,169,199,150,250,184,103,254,150,94,218,252,165,62,16,105,143,244,76,190,
184,123,22,94,68,159,47,179,245,53,61,244,176,255,0,101,126,218,252,165,29,159,233,205,255,0,225,50,122,225,236,89,
44,146,92,190,207,212,213,45,243,232,61,152,87,237,175,202,87,238,250,11,237,132,191,207,48,246,43,228,89,114,251,63,
83,91,223,54,141,245,97,95,182,191,40,61,32,70,27,226,97,6,253,243,255,0,178,44,145,240,212,236,253,68,183,208,
166,151,155,133,251,255,0,161,79,132,3,249,37,190,188,251,22,94,68,254,126,195,87,206,131,251,47,223,125,197,14,126,
121,225,133,51,215,159,98,203,200,171,151,216,106,123,230,205,255,0,166,94,219,238,40,115,228,167,250,45,158,185,222,197,
124,140,185,125,134,183,190,93,71,254,153,123,111,184,169,207,50,159,232,200,253,115,150,75,39,92,190,195,83,223,30,163,
255,0,78,189,169,21,57,218,99,195,15,140,127,138,229,86,81,30,87,97,173,239,137,85,236,195,175,106,69,14,116,159,
149,4,126,177,202,172,166,60,174,196,107,123,224,214,127,228,47,106,69,14,113,169,191,240,40,190,123,150,94,74,135,41,
246,26,94,239,113,15,252,152,245,200,163,179,117,73,225,73,16,253,55,123,86,75,43,135,41,246,26,229,187,172,67,217,
74,61,114,239,35,238,182,170,214,240,88,190,115,189,170,249,50,28,175,113,143,203,156,75,255,0,46,61,114,239,42,115,
101,103,226,208,252,231,123,83,201,176,227,125,134,31,45,177,94,142,61,114,239,42,115,77,97,254,111,23,206,119,181,85,
150,195,141,246,24,75,118,120,167,254,92,122,223,121,95,186,106,179,252,222,31,167,218,178,242,124,56,217,173,238,195,18,
254,164,123,123,202,59,49,85,31,228,32,250,125,171,37,128,135,27,52,189,213,98,95,212,143,111,121,140,227,213,71,140,
80,250,15,181,100,176,80,92,44,211,45,210,226,37,182,49,237,239,42,113,170,147,252,148,62,131,237,85,97,35,198,205,
111,116,21,223,213,143,87,234,99,56,173,67,184,199,15,160,251,86,94,45,30,54,106,121,221,103,182,43,171,245,40,113,
25,79,242,113,122,22,94,2,60,102,167,154,213,127,85,117,16,107,229,249,17,250,21,240,43,140,193,230,85,56,151,81,
95,12,144,254,4,126,133,124,18,48,120,250,143,129,117,21,53,79,63,130,207,66,170,154,48,120,201,190,5,212,65,168,
127,201,103,161,93,4,98,241,82,124,8,175,92,239,146,223,66,104,35,15,24,151,18,43,214,186,252,27,232,87,68,199,
195,62,33,214,30,198,250,21,209,39,132,100,106,61,131,208,150,38,155,42,169,128,64,16,4,1,0,64,74,2,46,128,
148,4,32,28,208,4,1,1,40,8,228,128,158,72,0,64,71,36,4,168,7,157,80,46,133,184,186,11,132,4,160,33,
1,60,208,92,132,2,251,168,46,60,234,129,112,130,227,146,2,80,92,40,46,2,20,37,128,75,1,201,44,2,88,4,
176,27,32,8,2,2,84,45,200,64,79,52,4,32,39,154,11,139,238,133,184,186,22,228,223,154,22,229,174,165,140,147,
23,75,22,226,233,97,118,72,42,88,170,68,135,37,140,148,137,15,239,82,198,90,108,176,113,82,198,74,163,36,61,77,
19,53,81,151,18,119,169,162,108,85,89,118,204,66,197,192,221,26,236,200,42,15,106,199,65,27,163,137,151,25,118,204,
86,46,38,232,87,102,77,97,205,32,149,141,172,110,240,154,74,198,179,163,18,83,85,129,197,133,178,91,187,129,91,84,
173,40,245,28,25,210,85,41,87,75,106,180,189,91,25,160,93,167,130,229,158,120,251,143,185,119,13,50,244,199,46,103,
153,132,197,128,208,201,85,25,45,187,122,249,62,243,16,61,132,117,143,112,231,226,119,33,121,143,214,205,205,116,248,123,
206,33,94,53,80,209,199,37,101,65,39,249,40,88,100,112,243,134,91,206,160,63,54,123,156,250,72,136,244,221,136,123,
239,133,84,226,216,246,109,196,143,82,232,160,128,10,121,166,121,115,230,50,188,235,107,67,75,238,214,142,23,223,146,88,
151,63,95,120,115,36,120,99,60,103,61,193,172,3,240,137,54,31,177,11,115,243,111,72,190,234,167,229,252,233,140,101,
92,19,44,193,85,14,31,88,250,55,98,71,17,150,55,205,161,218,92,99,12,104,209,184,34,247,118,219,170,75,159,24,
204,254,232,206,147,243,38,21,38,13,77,140,187,1,194,94,28,215,209,225,37,241,153,67,141,200,146,119,57,211,73,123,
155,234,125,183,181,173,178,150,7,202,244,135,91,96,169,73,32,14,10,2,32,129,245,88,132,52,204,220,200,240,203,121,
74,194,172,212,32,228,248,14,86,7,13,44,78,34,20,35,182,77,46,182,110,99,85,13,155,49,213,189,134,236,15,208,
211,220,209,97,245,46,54,18,26,52,98,159,238,231,115,186,28,82,171,153,215,148,93,210,118,93,17,73,47,113,168,194,
28,108,74,228,88,234,156,245,106,63,80,101,105,164,232,75,220,123,136,230,134,57,180,249,143,54,105,101,45,255,0,124,
141,143,107,132,94,77,49,153,102,242,201,31,114,202,218,236,104,210,180,116,158,210,61,204,208,96,89,19,163,252,205,211,
22,101,213,21,36,109,56,125,60,128,2,240,198,233,116,129,151,254,82,71,152,163,111,233,114,186,200,194,58,149,217,189,
209,62,114,143,62,116,161,157,250,110,206,216,140,20,108,193,104,153,79,73,6,173,77,195,105,228,46,31,123,105,220,233,
99,75,1,252,41,38,191,23,38,195,21,175,91,54,58,20,205,149,93,41,251,164,241,172,247,137,177,250,48,106,33,75,
131,97,128,220,210,197,43,203,46,209,242,180,107,187,185,190,80,123,17,178,197,221,220,221,232,247,44,80,226,125,60,226,
93,41,230,92,101,181,120,141,4,239,146,185,221,107,29,73,69,93,33,218,40,164,27,63,193,160,182,167,223,79,88,230,
6,252,82,76,123,4,86,187,154,184,255,0,70,56,230,120,233,191,22,207,253,50,86,97,217,127,40,97,210,136,226,165,
53,237,120,146,150,35,247,184,24,225,241,24,70,239,113,241,156,92,237,45,36,236,185,26,215,118,97,131,51,31,116,47,
186,103,7,162,195,168,93,247,13,148,135,135,71,76,232,204,108,168,44,45,107,92,246,143,136,30,225,27,26,195,241,99,
103,110,164,216,22,182,124,99,167,206,146,234,250,71,233,90,170,104,234,204,248,70,28,95,73,135,88,248,174,104,117,223,
48,29,178,62,238,191,102,145,200,42,181,17,235,122,143,161,116,0,107,29,208,15,73,84,217,81,209,191,54,84,196,200,
162,139,172,12,127,84,99,45,107,154,79,3,227,205,99,195,86,157,198,202,237,11,82,55,50,116,120,103,185,171,34,215,
102,172,198,105,106,179,246,41,78,96,195,176,141,109,144,209,199,112,111,37,182,3,80,107,156,127,178,214,11,146,226,216,
194,118,63,50,215,85,212,87,226,51,215,86,78,249,234,39,145,211,75,43,205,220,247,184,221,206,61,228,146,80,91,132,
246,189,15,101,15,187,94,150,48,220,46,170,50,250,8,29,225,149,182,23,188,44,32,150,126,155,180,179,244,144,170,77,
158,163,221,21,210,20,153,207,165,25,48,202,121,217,38,23,130,234,164,135,71,196,124,196,222,103,129,249,192,52,127,101,
129,46,91,38,207,141,150,184,247,142,192,137,152,184,216,253,55,209,12,204,232,123,220,241,141,116,169,91,74,14,33,140,
90,12,50,57,91,113,32,107,156,34,27,254,11,165,107,222,225,205,176,142,212,106,229,90,149,207,206,53,184,149,102,41,
139,212,226,56,141,68,149,53,149,50,62,105,167,144,221,210,72,226,75,156,79,105,37,12,111,168,253,95,158,114,86,98,
233,15,161,62,139,114,223,71,222,9,239,4,84,173,158,166,89,167,107,25,27,250,166,52,72,254,110,13,113,168,184,104,
39,83,157,182,225,101,97,180,224,231,140,227,147,114,206,7,149,186,3,202,213,240,213,224,177,226,84,238,204,184,168,112,
211,57,51,52,200,205,64,219,115,119,62,196,129,166,54,92,233,43,16,123,206,156,178,254,15,152,243,173,6,109,233,35,
25,135,14,201,56,13,43,154,220,54,2,91,85,95,57,145,206,116,49,11,89,161,193,177,48,56,95,197,104,224,5,193,
21,163,199,123,166,177,76,125,221,19,101,74,35,71,71,133,225,179,134,79,61,45,51,195,35,107,196,99,169,167,137,156,
92,200,152,227,114,5,183,105,38,229,82,51,242,176,39,154,197,153,69,147,199,146,25,173,102,64,64,11,27,27,148,172,
46,150,26,68,23,37,140,92,136,212,173,140,116,138,221,91,19,72,93,12,110,69,251,208,92,18,132,8,46,46,130,225,
9,114,21,177,46,18,192,32,9,96,46,150,23,9,96,69,213,33,55,64,69,212,23,10,129,123,160,184,80,14,229,65,
40,8,190,232,2,0,128,121,80,11,160,23,65,112,128,93,0,186,1,116,23,23,65,112,132,8,5,251,16,92,32,8,
8,228,128,108,128,32,8,7,36,1,0,64,16,4,3,154,0,128,32,8,2,0,128,32,8,2,0,128,32,8,0,40,
2,0,128,148,1,0,64,66,0,128,148,4,114,64,77,208,16,128,32,37,1,8,9,64,16,4,40,185,65,113,125,208,
18,13,144,16,128,158,106,0,133,8,2,1,125,146,192,37,128,64,10,0,160,8,91,139,161,110,77,251,80,183,23,65,
113,116,23,38,232,91,139,237,100,45,201,186,150,23,36,20,177,116,133,212,177,146,145,58,146,198,74,69,131,148,177,146,
153,96,254,106,88,205,76,176,145,71,19,98,170,100,18,236,177,209,54,170,197,233,37,140,98,140,108,238,211,12,160,197,
33,228,1,218,254,109,143,153,99,86,47,193,189,29,171,90,55,96,107,83,88,184,170,206,208,159,155,46,135,170,254,167,
102,105,212,209,207,73,93,37,36,237,180,145,184,180,173,244,170,70,164,84,227,177,157,86,59,7,87,5,94,120,122,202,
210,139,179,253,243,240,31,168,58,5,192,35,195,186,23,168,197,31,174,41,241,186,247,253,242,55,144,243,5,59,116,52,
119,14,178,73,13,255,0,178,179,56,169,30,175,62,208,231,12,103,162,92,79,1,200,249,123,22,198,171,234,163,109,52,
177,225,240,186,121,35,166,4,62,105,29,109,236,67,99,103,126,178,21,218,25,242,255,0,114,230,12,231,116,135,140,230,
169,225,107,134,15,64,99,137,207,22,44,154,160,152,129,29,225,157,119,210,132,71,232,236,193,155,37,203,89,47,20,205,
174,0,51,11,129,245,1,142,189,221,32,22,141,162,221,178,58,61,251,46,161,118,31,207,173,78,149,238,146,87,23,189,
198,238,115,141,201,39,137,66,2,208,16,21,38,195,100,5,75,248,170,14,182,13,9,166,166,168,198,228,176,108,0,178,
27,254,20,132,126,203,253,43,175,197,207,78,81,160,184,118,244,30,187,115,184,119,133,165,87,54,158,202,105,168,243,201,
247,124,78,41,46,115,139,157,114,73,185,43,157,171,128,242,237,201,189,41,109,36,27,33,79,77,153,186,64,205,249,198,
135,13,163,204,216,237,78,37,6,25,31,83,72,201,131,64,133,186,90,219,13,32,95,197,99,69,205,205,154,20,10,220,
39,159,240,234,198,225,239,160,101,92,237,165,146,65,43,224,108,132,70,231,180,16,28,91,123,18,1,32,30,242,170,48,
146,185,138,57,230,137,146,49,146,189,173,145,186,94,3,136,15,23,6,199,180,92,3,230,84,197,106,54,176,217,177,24,
43,218,112,169,234,98,169,148,117,32,83,189,205,123,245,109,163,197,55,55,225,110,104,139,37,109,135,232,46,151,103,135,
162,238,130,176,46,137,176,218,134,183,17,173,135,194,49,71,70,119,62,54,169,47,110,78,145,161,131,251,48,118,20,65,
187,43,31,159,241,28,193,142,227,17,67,22,45,140,98,21,204,132,6,196,218,170,135,202,35,3,97,164,56,155,42,96,
82,131,23,197,48,185,36,147,12,196,106,232,223,35,12,111,117,60,206,140,185,164,88,131,164,139,139,19,178,196,205,51,
83,81,230,133,185,181,65,138,226,88,85,96,171,194,235,234,104,170,0,45,19,83,74,232,222,1,226,46,15,4,68,122,
204,21,85,117,117,181,111,169,172,168,150,162,121,13,223,44,175,47,115,143,105,39,114,178,49,49,11,243,81,149,30,175,
37,244,137,153,242,1,196,31,150,167,166,130,74,232,219,28,146,203,78,201,92,208,210,72,210,92,60,93,205,246,236,29,
129,6,195,202,185,207,123,203,222,226,231,19,114,73,185,37,25,16,212,66,134,87,54,101,196,177,9,176,200,176,233,107,
234,95,71,11,139,226,166,116,174,49,198,227,196,181,164,216,19,218,21,37,141,91,110,151,9,29,10,92,123,27,162,195,
37,195,169,49,122,232,40,229,253,242,154,42,135,178,55,249,90,13,138,92,26,5,215,64,246,27,21,120,150,33,92,216,
91,91,93,81,82,33,103,87,16,154,87,63,171,111,201,109,201,176,238,10,152,153,113,12,111,24,197,227,165,102,41,138,
86,86,182,146,17,79,78,42,38,116,130,24,199,6,50,231,197,104,236,8,13,21,25,146,36,94,202,25,162,110,16,202,
226,232,75,145,116,37,194,18,228,33,46,16,92,149,108,46,69,210,196,8,2,88,14,72,5,213,4,113,66,19,201,64,
66,164,23,80,162,253,138,144,32,28,144,16,128,158,104,7,122,0,80,4,4,32,8,9,221,1,8,2,0,128,115,64,
74,2,16,14,104,2,0,128,32,36,160,33,0,64,16,4,0,32,8,2,0,128,32,39,138,2,16,14,72,7,36,1,
0,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,230,128,32,8,9,242,160,5,1,8,2,0,128,32,8,2,
0,128,32,28,208,18,128,132,4,249,208,16,128,148,1,0,64,20,40,84,14,40,7,149,0,186,11,139,160,184,64,74,
133,9,96,16,4,176,8,2,133,184,75,1,197,5,201,65,113,114,133,184,186,22,228,220,160,184,186,23,72,144,226,165,
140,180,137,212,150,42,145,96,238,245,44,103,166,56,247,160,110,251,78,235,97,118,61,133,117,208,120,216,141,20,118,150,
62,115,194,56,60,118,185,188,15,117,151,1,79,197,42,218,95,66,79,87,51,226,232,124,7,172,150,21,238,131,5,225,
105,107,196,208,143,156,184,103,77,108,146,227,148,22,169,45,173,89,159,104,203,29,39,225,25,39,220,233,133,69,137,207,
22,37,141,74,218,184,240,172,54,158,54,134,211,68,215,218,55,212,144,65,179,164,124,207,222,238,112,99,91,179,77,215,
100,120,157,136,249,102,33,210,223,72,85,24,221,118,33,75,154,177,92,52,214,70,232,36,135,14,171,146,8,196,78,181,
227,13,105,217,132,139,217,46,98,209,245,239,114,180,213,51,82,231,10,9,250,184,176,200,226,164,171,146,178,89,116,54,
25,186,195,19,47,127,22,197,178,72,110,120,105,219,137,84,169,158,43,165,126,153,106,179,134,23,54,89,195,186,216,48,
216,177,90,137,67,218,240,4,244,224,49,144,49,192,113,182,135,188,222,247,115,251,26,16,135,201,152,237,148,41,36,221,
11,99,19,201,3,138,164,102,198,23,135,79,138,98,44,165,135,107,238,231,158,12,111,50,127,247,191,5,163,17,94,52,
96,231,35,179,202,50,170,185,150,38,56,122,90,175,181,240,37,194,223,239,91,212,116,113,154,184,67,217,134,81,184,120,
37,55,138,219,126,17,230,73,230,127,106,226,225,105,202,206,172,254,148,142,247,62,198,210,82,142,95,133,127,194,167,169,
115,190,22,248,223,199,212,115,58,144,230,94,246,43,149,165,99,161,84,20,163,123,152,221,29,191,9,100,165,115,68,169,
91,132,166,157,248,172,174,107,113,34,221,202,152,216,16,132,104,239,100,124,197,6,82,233,23,6,204,149,56,115,49,8,
176,250,182,84,186,153,238,211,175,73,228,121,56,113,4,237,112,46,8,85,24,61,165,243,214,110,173,207,25,251,18,204,
149,186,129,170,151,239,81,184,223,169,136,109,27,60,205,0,119,155,158,104,193,231,2,133,72,155,89,12,172,77,144,88,
139,33,44,66,183,37,130,133,37,8,66,1,116,32,64,21,176,10,129,125,212,1,80,54,66,5,10,79,157,44,91,144,
160,184,65,112,173,136,46,150,2,232,1,226,169,8,64,46,128,95,100,2,232,46,20,3,200,132,35,154,160,148,1,0,
242,32,33,0,64,16,19,205,1,27,32,28,144,19,197,1,8,2,0,128,32,8,2,2,80,16,128,32,8,2,2,80,
16,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,2,1,205,0,64,16,4,1,0,64,16,4,1,
0,64,16,4,1,0,64,16,4,4,246,32,8,8,64,16,4,1,0,64,16,4,1,0,64,16,4,1,0,243,32,8,
9,228,128,4,2,232,7,52,4,32,39,138,2,16,11,160,37,0,186,0,133,28,144,11,160,185,55,8,46,47,220,130,
228,32,10,1,117,65,42,20,115,64,16,19,117,11,113,231,65,112,10,22,224,29,208,169,147,169,66,220,216,163,173,168,
195,235,162,172,164,149,209,205,19,181,49,227,145,88,85,165,26,176,112,154,186,103,47,3,152,87,192,98,33,138,195,75,
70,112,119,79,247,193,198,184,78,245,69,37,38,105,6,179,8,142,58,108,78,215,158,128,29,34,83,242,226,253,173,93,
116,42,207,5,230,86,119,135,4,184,185,159,121,236,241,56,12,54,234,47,138,203,34,169,226,182,206,150,197,39,202,167,
211,195,30,163,206,73,79,60,18,190,41,227,116,114,48,217,204,120,32,180,247,133,218,70,113,154,82,139,186,60,21,124,
61,92,61,71,74,180,92,100,182,166,172,215,168,245,20,57,220,225,157,12,226,249,26,146,132,182,92,99,18,167,172,174,
172,116,159,26,42,118,59,170,133,173,183,203,145,238,113,39,123,50,195,98,179,52,30,78,193,198,231,138,3,32,4,108,
22,55,51,81,101,155,126,31,66,141,155,99,3,163,135,96,117,120,174,167,194,4,116,236,253,242,162,77,152,223,63,51,
220,23,23,17,140,133,13,82,214,222,197,194,119,121,78,231,49,89,163,114,164,173,78,63,74,111,232,175,95,11,230,90,
248,236,101,172,196,105,176,250,71,225,152,51,142,151,109,45,73,248,210,30,239,253,251,86,186,84,37,86,74,173,127,82,
226,57,248,236,214,134,95,70,88,12,173,234,127,74,124,50,232,230,232,217,193,119,172,227,52,141,151,57,158,90,44,201,
174,205,181,214,26,38,245,82,202,197,75,182,89,36,107,148,202,95,177,91,26,219,32,149,76,46,65,40,27,33,8,74,
16,93,11,113,114,133,184,186,18,225,9,114,16,92,43,98,92,37,129,23,66,92,93,5,197,213,23,1,5,194,0,160,
23,221,81,114,84,4,95,117,69,197,212,23,38,251,32,184,186,162,228,18,130,227,200,132,23,40,46,46,128,114,217,0,
64,66,0,128,158,104,8,64,16,4,1,0,64,16,4,3,154,2,109,222,128,132,1,0,64,16,19,196,32,33,1,62,
100,4,32,8,2,0,128,32,8,2,0,128,32,8,7,36,1,0,64,16,4,1,0,64,16,23,150,39,193,51,162,145,
186,92,211,98,16,20,64,16,4,1,0,64,16,4,1,0,64,16,14,8,2,0,128,32,8,2,0,128,32,8,2,0,
128,32,8,2,0,128,32,8,2,0,128,32,8,7,36,3,100,1,0,64,15,20,1,0,64,16,11,160,8,2,0,128,
32,8,9,224,128,128,128,32,37,1,23,217,0,64,16,4,1,0,64,16,18,128,93,10,20,23,23,84,92,155,168,46,
18,197,184,186,88,92,93,44,46,89,143,115,30,30,194,90,224,110,8,54,33,70,174,172,204,233,212,116,228,165,23,102,
143,68,220,209,29,117,51,105,115,21,3,49,6,52,105,109,67,78,137,216,63,59,240,188,235,172,121,115,165,39,60,44,
180,121,182,199,171,131,212,123,136,110,202,24,250,81,195,231,180,21,116,181,41,175,54,170,255,0,119,214,232,145,65,131,
229,234,224,14,31,152,69,51,221,194,28,66,34,210,15,102,182,220,121,214,94,53,137,165,253,229,43,243,197,252,30,179,
90,200,178,60,118,188,22,61,83,111,234,213,139,90,255,0,170,55,143,172,159,185,58,160,235,197,139,96,178,183,147,133,
107,69,253,41,229,40,112,194,75,253,172,61,195,226,47,252,60,85,9,46,53,86,63,27,27,16,229,138,112,111,136,102,
76,30,149,128,111,162,110,185,222,129,111,173,107,150,99,39,253,221,41,63,85,142,93,29,198,210,134,188,102,97,66,154,
230,150,155,234,93,230,71,75,146,112,99,174,6,213,227,181,3,129,148,117,80,95,243,120,159,61,212,75,29,95,233,90,
154,235,102,199,83,114,217,79,157,79,79,23,81,113,249,148,250,182,179,143,138,230,76,75,21,107,96,145,236,130,153,187,
50,158,6,232,99,71,101,130,229,225,240,20,168,189,37,174,92,111,105,231,179,157,214,99,179,72,170,51,106,20,150,200,
69,90,43,212,182,156,155,221,114,207,53,114,110,134,73,216,157,72,93,34,46,74,18,228,33,46,55,65,112,173,136,16,
11,160,27,37,128,186,11,139,242,66,92,93,5,200,186,11,133,72,46,128,95,116,45,199,145,8,16,16,128,32,36,32,
35,206,128,32,38,232,5,212,1,80,60,136,8,60,80,4,3,154,2,110,128,132,1,0,64,16,4,1,0,64,16,4,
1,0,64,78,202,2,21,1,0,230,128,32,8,2,0,128,32,8,2,1,100,1,0,64,16,4,3,146,1,116,4,243,
64,66,2,80,16,128,32,8,5,247,64,16,4,7,70,143,6,174,173,166,19,194,35,12,36,129,173,250,111,228,238,64,
116,106,169,162,175,241,100,180,53,45,28,120,130,63,104,239,228,128,226,207,67,85,76,79,89,19,180,252,166,238,15,157,
1,174,128,32,8,2,0,128,32,8,2,1,193,0,64,79,152,32,33,0,64,16,4,1,0,64,16,4,1,0,64,16,
4,1,0,64,16,4,1,0,64,16,4,1,0,64,74,2,16,18,128,132,1,0,64,44,128,32,8,2,2,80,16,128,
148,4,32,8,9,64,66,0,128,114,64,16,18,128,132,4,238,128,32,22,64,7,20,1,11,112,128,32,8,5,236,160,
184,10,144,92,129,197,11,113,232,80,14,28,10,1,115,218,168,184,64,77,212,23,9,98,220,37,133,199,157,5,199,161,
44,46,15,149,9,114,21,1,8,16,161,0,80,15,58,16,122,10,0,168,33,1,54,217,0,178,1,109,144,11,32,8,
5,187,194,1,110,244,1,1,8,5,144,4,1,1,60,144,16,128,32,8,2,0,128,32,8,2,0,128,32,8,2,0,
128,32,8,2,2,80,16,128,32,8,2,0,128,32,37,1,8,2,0,128,32,8,2,0,128,32,8,2,0,128,32,8,
2,0,128,32,47,28,82,202,240,216,163,123,220,120,6,130,74,3,208,80,101,214,68,193,85,140,187,171,104,220,82,180,
253,241,255,0,156,127,1,190,93,251,7,52,6,42,172,102,33,62,152,160,107,216,209,164,105,58,90,7,96,29,136,13,
201,90,217,54,120,189,183,7,129,30,68,6,179,42,166,142,184,193,172,185,189,167,143,208,128,221,28,121,122,2,2,72,
238,30,128,128,134,52,23,112,30,128,128,204,26,59,7,205,8,11,6,55,228,183,230,132,4,22,50,255,0,21,191,52,
32,32,177,159,37,191,52,32,1,160,241,13,244,4,4,245,108,249,13,249,161,1,109,13,27,105,111,205,8,8,0,91,
131,126,104,64,90,194,195,102,252,208,128,176,107,79,224,183,230,132,40,115,90,70,237,111,205,8,67,22,150,143,193,111,
160,32,44,26,223,144,223,154,16,22,210,219,124,70,252,208,128,179,88,219,124,86,252,208,128,130,198,252,150,252,208,128,
130,214,252,134,252,208,128,171,154,223,146,223,154,16,20,49,178,215,208,223,154,16,0,198,95,226,55,230,132,5,180,50,
255,0,17,191,52,32,50,134,48,223,196,111,205,8,8,115,91,167,226,183,230,132,41,45,0,112,13,31,162,61,136,84,
54,46,224,223,154,18,192,135,90,223,21,191,52,32,49,31,35,126,104,64,65,107,111,241,91,243,66,17,139,1,248,45,
249,161,1,34,215,248,173,249,161,1,149,128,31,193,103,205,10,88,165,236,47,241,89,243,71,177,80,44,62,75,126,104,
246,40,91,139,15,146,207,154,17,139,149,33,182,248,173,249,161,10,80,129,242,91,243,66,50,25,3,91,167,226,183,230,
143,98,133,40,224,62,75,126,104,84,21,32,95,131,126,104,68,66,165,162,228,217,183,252,208,160,32,118,88,124,208,170,
5,155,196,108,223,154,16,27,240,159,20,108,223,154,61,138,88,206,229,156,1,27,181,191,52,123,16,183,49,144,208,126,
35,62,104,246,32,185,87,90,223,21,159,52,32,48,58,223,37,191,52,33,27,44,192,15,224,183,230,143,98,22,228,56,
216,216,6,124,209,236,65,115,44,102,195,96,207,152,61,136,46,100,214,123,25,243,7,177,44,20,216,36,246,55,230,143,
98,88,105,176,231,186,214,187,126,96,246,38,138,30,17,152,203,221,127,193,249,141,246,41,162,139,225,36,72,36,252,159,
154,61,137,100,93,54,89,183,191,224,252,209,236,75,32,166,203,2,123,71,205,30,196,209,69,240,178,45,115,110,35,230,
143,98,154,40,203,194,72,92,219,240,126,104,246,38,138,47,132,101,192,184,185,211,243,71,177,75,34,248,70,81,236,105,
59,128,127,68,123,18,193,201,178,122,166,1,241,91,243,71,177,80,99,116,77,39,123,122,7,177,8,71,86,209,200,124,
209,236,66,54,84,177,182,224,62,104,64,75,98,103,96,249,163,216,128,135,70,208,118,107,71,232,132,23,44,215,61,188,
29,111,209,30,197,52,81,124,36,145,119,79,53,190,56,249,141,246,38,138,50,240,211,227,48,190,162,112,118,144,124,198,
251,19,65,15,15,62,50,241,84,207,171,247,193,243,27,236,77,4,60,60,248,205,135,85,84,127,88,62,99,125,138,168,
35,23,90,124,101,122,217,79,23,143,154,223,98,186,40,195,194,72,163,222,251,113,31,52,123,18,200,197,205,152,156,231,
118,143,154,61,137,100,52,217,141,196,158,36,124,209,236,75,32,230,202,18,116,254,15,205,30,196,177,52,153,64,231,118,
143,154,61,137,100,52,217,145,174,119,61,63,52,123,21,178,46,155,50,135,58,255,0,131,243,71,177,44,71,38,73,113,
191,224,252,209,236,75,19,73,145,115,216,223,154,61,137,97,164,202,151,31,236,252,209,236,75,19,73,149,46,63,217,249,
163,216,150,14,76,187,73,211,123,55,230,143,98,5,38,93,164,246,55,230,132,177,116,153,46,54,109,244,183,230,132,65,
179,29,201,249,63,52,123,16,154,76,158,92,27,243,71,177,84,66,13,190,75,126,104,65,114,155,95,131,126,104,66,54,
65,2,220,27,243,66,132,43,97,242,91,243,66,182,43,26,90,118,210,223,154,16,132,22,54,231,197,111,205,8,81,165,
182,248,173,249,161,65,114,193,173,249,45,249,161,86,46,73,107,109,241,91,243,66,34,148,210,223,146,223,154,16,133,116,
55,228,183,230,133,72,78,150,252,150,252,208,128,130,214,252,150,252,208,162,41,22,28,116,183,230,133,72,1,223,226,183,
230,132,4,150,183,228,55,230,132,35,35,75,126,67,62,104,64,65,99,45,241,27,243,66,6,84,177,191,37,191,52,32,
42,26,223,146,223,154,16,133,154,5,175,165,191,52,33,69,129,252,22,252,208,128,157,45,249,45,249,161,0,210,223,146,
223,154,16,132,233,104,252,22,250,2,2,44,62,75,126,104,66,144,64,191,197,111,205,8,64,3,111,241,90,63,68,33,
81,14,177,226,214,159,209,8,66,3,91,242,91,243,66,2,116,182,255,0,17,191,52,42,84,93,140,103,200,103,205,10,
16,144,198,94,218,25,243,66,0,26,209,193,140,31,162,16,168,22,182,255,0,21,191,52,32,100,232,103,13,45,249,161,
8,81,204,103,200,111,205,8,10,105,109,237,161,159,52,32,26,25,242,27,243,66,2,58,168,254,67,125,1,1,118,177,
128,236,198,250,2,2,214,111,201,111,205,8,9,13,109,207,136,223,154,16,16,230,182,223,17,191,52,32,42,26,211,248,
45,244,4,5,131,25,242,27,232,8,12,117,53,50,210,192,231,68,109,220,54,31,66,3,205,84,226,21,85,94,44,146,
89,151,248,141,216,32,53,144,31,255,217
};

// ---------------------------------------------------------------------
//  Interface: dark red theme (background artwork is embedded above)
// ---------------------------------------------------------------------
namespace ui
{
    inline void drawNoteIcon(juce::Graphics& g, juce::Rectangle<float> r, juce::Colour c)
    {
        const float s = r.getHeight(), x = r.getX(), y = r.getY();
        g.setColour(c);
        juce::Path head; head.addEllipse(-0.18f*s, -0.13f*s, 0.36f*s, 0.26f*s);
        g.fillPath(head, juce::AffineTransform::rotation(-0.35f).translated(x+0.22f*s, y+0.78f*s));
        g.fillPath(head, juce::AffineTransform::rotation(-0.35f).translated(x+0.72f*s, y+0.62f*s));
        g.fillRect(x+0.36f*s, y+0.12f*s, 0.07f*s, 0.64f*s);
        g.fillRect(x+0.86f*s, y+0.00f*s, 0.07f*s, 0.60f*s);
        juce::Path beam;
        beam.startNewSubPath(x+0.36f*s, y+0.12f*s); beam.lineTo(x+0.93f*s, y+0.00f*s);
        beam.lineTo(x+0.93f*s, y+0.17f*s);          beam.lineTo(x+0.36f*s, y+0.29f*s);
        beam.closeSubPath(); g.fillPath(beam);
    }
    inline void drawLayersIcon(juce::Graphics& g, juce::Rectangle<float> r, juce::Colour c)
    {
        const float s = r.getHeight(), x = r.getX(), y = r.getY();
        g.setColour(c);
        juce::Path top;
        top.startNewSubPath(x+0.50f*s, y+0.04f*s); top.lineTo(x+0.98f*s, y+0.30f*s);
        top.lineTo(x+0.50f*s, y+0.56f*s);          top.lineTo(x+0.02f*s, y+0.30f*s);
        top.closeSubPath(); g.fillPath(top);
        for (int i = 0; i < 2; ++i)
        {
            const float o = 0.22f * (float) (i + 1);
            juce::Path chev;
            chev.startNewSubPath(x+0.04f*s, y+(0.50f+o)*s); chev.lineTo(x+0.50f*s, y+(0.76f+o)*s - 0.0f*s);
            chev.lineTo(x+0.96f*s, y+(0.50f+o)*s);
            g.strokePath(chev, juce::PathStrokeType(0.10f*s, juce::PathStrokeType::mitered, juce::PathStrokeType::butt));
        }
    }
    inline void drawSyncIcon(juce::Graphics& g, juce::Rectangle<float> r, juce::Colour c)
    {
        const float s = juce::jmin(r.getWidth(), r.getHeight());
        const float cx = r.getCentreX(), cy = r.getCentreY(), rad = 0.34f * s;
        g.setColour(c);
        for (int k = 0; k < 2; ++k)
        {
            const float a0 = 0.35f + 3.14159265f * (float) k, a1 = 2.55f + 3.14159265f * (float) k;
            juce::Path arc; arc.addCentredArc(cx, cy, rad, rad, 0.0f, a0, a1, true);
            g.strokePath(arc, juce::PathStrokeType(0.13f*s, juce::PathStrokeType::curved, juce::PathStrokeType::butt));
            const float px = cx + rad * std::sin(a1), py = cy - rad * std::cos(a1);
            const float nx = std::sin(a1), ny = -std::cos(a1), tx = std::cos(a1), ty = std::sin(a1);
            juce::Path head;
            head.startNewSubPath(px + tx*0.24f*s, py + ty*0.24f*s);
            head.lineTo(px + nx*0.19f*s, py + ny*0.19f*s);
            head.lineTo(px - nx*0.19f*s, py - ny*0.19f*s);
            head.closeSubPath(); g.fillPath(head);
        }
    }
}

class ImproLook : public juce::LookAndFeel_V4
{
public:
    ImproLook()
    {
        setColour(juce::PopupMenu::backgroundColourId, juce::Colour(0xff0c0c0e));
        setColour(juce::PopupMenu::textColourId, juce::Colours::white);
        setColour(juce::PopupMenu::highlightedBackgroundColourId, juce::Colour(0xffc40012));
        setColour(juce::PopupMenu::highlightedTextColourId, juce::Colours::white);
        setColour(juce::ComboBox::textColourId, juce::Colours::white);
        setColour(juce::ComboBox::backgroundColourId, juce::Colours::transparentBlack);
        setColour(juce::ComboBox::outlineColourId, juce::Colours::transparentBlack);
        setColour(juce::Slider::textBoxTextColourId, juce::Colour(0xffe8e8e8));
        setColour(juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
        setColour(juce::Slider::textBoxBackgroundColourId, juce::Colours::transparentBlack);
    }
    juce::Font getLabelFont(juce::Label& l) override
    {
        if (dynamic_cast<juce::Slider*>(l.getParentComponent()) != nullptr) return juce::Font(12.0f, juce::Font::bold);
        return l.getFont();
    }
    void drawRotarySlider(juce::Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, juce::Slider&) override
    {
        const auto r = juce::Rectangle<float>((float) x, (float) y, (float) w, (float) h).reduced(5.0f);
        const float rad = juce::jmin(r.getWidth(), r.getHeight()) * 0.5f, cx = r.getCentreX(), cy = r.getCentreY(), ang = a0 + pos * (a1 - a0);
        juce::Path track; track.addCentredArc(cx, cy, rad, rad, 0.0f, a0, a1, true);
        g.setColour(juce::Colour(0xff2b1215)); g.strokePath(track, juce::PathStrokeType(3.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        juce::Path val; val.addCentredArc(cx, cy, rad, rad, 0.0f, a0, ang, true);
        g.setColour(juce::Colour(0xffff2a2a)); g.strokePath(val, juce::PathStrokeType(3.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        const float br = rad * 0.70f;
        g.setGradientFill(juce::ColourGradient(juce::Colour(0xff3a3a40), cx, cy - br, juce::Colour(0xff0c0c0f), cx, cy + br, false));
        g.fillEllipse(cx - br, cy - br, br * 2.0f, br * 2.0f);
        g.setColour(juce::Colour(0xff550a10)); g.drawEllipse(cx - br, cy - br, br * 2.0f, br * 2.0f, 1.0f);
        g.setColour(juce::Colours::white);
        g.drawLine(cx + std::sin(ang) * br * 0.35f, cy - std::cos(ang) * br * 0.35f, cx + std::sin(ang) * br * 0.92f, cy - std::cos(ang) * br * 0.92f, 2.2f);
    }
    void drawToggleButton(juce::Graphics& g, juce::ToggleButton& b, bool over, bool) override
    {
        const auto r = b.getLocalBounds().toFloat().reduced(1.0f); const bool on = b.getToggleState();
        g.setColour(on ? juce::Colour(0xffc40f1c) : juce::Colour(0xff1b1b1f)); g.fillRoundedRectangle(r, r.getHeight() * 0.5f);
        g.setColour(juce::Colour(0xffff2a2a).withAlpha(over ? 1.0f : 0.75f)); g.drawRoundedRectangle(r, r.getHeight() * 0.5f, 1.3f);
        g.setColour(on ? juce::Colours::white : juce::Colour(0xff9a9a9a)); g.setFont(juce::Font(12.5f, juce::Font::bold));
        g.drawText(on ? "ON" : "OFF", b.getLocalBounds(), juce::Justification::centred, false);
    }
    juce::Font getComboBoxFont(juce::ComboBox&) override { return juce::Font(24.0f, juce::Font::bold); }
    void positionComboBoxText(juce::ComboBox& box, juce::Label& label) override
    {
        const int w = box.getWidth(), h = box.getHeight();
        if ((int) box.getProperties().getWithDefault("icon", 0) < 0)
        {
            label.setBounds(10, 0, w - 34, h); label.setFont(juce::Font(15.0f, juce::Font::bold));
            label.setJustificationType(juce::Justification::centredLeft); label.setMinimumHorizontalScale(0.7f); return;
        }
        label.setBounds((int) (0.25f * (float) w), 0, (int) (0.60f * (float) w), h);
        label.setFont(getComboBoxFont(box));
        label.setMinimumHorizontalScale(0.6f);
        label.setJustificationType(juce::Justification::centredLeft);
    }
    void drawComboBox(juce::Graphics& g, int w, int h, bool, int, int, int, int, juce::ComboBox& box) override
    {
        const auto r = juce::Rectangle<float>(0.0f, 0.0f, (float) w, (float) h);
        if ((int) box.getProperties().getWithDefault("icon", 0) < 0)
        {
            g.setColour(juce::Colour(0xff101014)); g.fillRoundedRectangle(r.reduced(1.0f), 7.0f);
            g.setColour(juce::Colour(0xffff2a2a).withAlpha(box.isMouseOver() ? 1.0f : 0.75f)); g.drawRoundedRectangle(r.reduced(1.0f), 7.0f, 1.3f);
            juce::Path t; const float ax = (float) w - 16.0f, ay = (float) h * 0.5f; t.addTriangle(ax - 6.0f, ay - 3.5f, ax + 6.0f, ay - 3.5f, ax, ay + 4.5f);
            g.setColour(juce::Colours::white); g.fillPath(t); return;
        }
        if (box.isMouseOver() || box.isPopupActive())
        {
            g.setColour(juce::Colour(0xffff1a1a).withAlpha(box.isPopupActive() ? 0.16f : 0.09f));
            g.fillRoundedRectangle(r.reduced(4.0f), 0.2f * (float) h);
        }
        const float is = 0.50f * (float) h;
        const auto icon = juce::Rectangle<float>(0.095f * (float) w, ((float) h - is) * 0.5f, is, is);
        const int kind = (int) box.getProperties().getWithDefault("icon", 0);
        if (kind == 0) ui::drawNoteIcon(g, icon, juce::Colour(0xffe6e6e6));
        else           ui::drawLayersIcon(g, icon, juce::Colour(0xffe6e6e6));
        juce::Path tri; const float ax = 0.895f * (float) w, ay = 0.5f * (float) h;
        tri.addTriangle(ax - 11.0f, ay - 6.0f, ax + 11.0f, ay - 6.0f, ax, ay + 8.0f);
        g.setColour(juce::Colours::white); g.fillPath(tri);
    }
};

class ModeButton final : public juce::Button
{
public:
    ModeButton() : juce::Button("mode") { setClickingTogglesState(true); setMouseCursor(juce::MouseCursor::PointingHandCursor); }
    void paintButton(juce::Graphics& g, bool over, bool down) override
    {
        const float w = (float) getWidth(), h = (float) getHeight();
        if (over || down)
        {
            g.setColour(juce::Colour(0xffff1a1a).withAlpha(down ? 0.18f : 0.09f));
            g.fillRoundedRectangle(4.0f, 4.0f, w - 8.0f, h - 8.0f, 0.5f * h - 4.0f);
        }
        const float is = 0.66f * h;
        ui::drawSyncIcon(g, juce::Rectangle<float>(0.218f * w - is * 0.5f, (h - is) * 0.5f, is, is), juce::Colour(0xffe2e2e2));
        const float dx = 0.382f * w;
        g.setColour(juce::Colour(0xffff2020).withAlpha(0.30f)); g.fillRect(dx - 3.0f, 0.18f * h, 6.0f, 0.64f * h);
        g.setColour(juce::Colour(0xffff2a2a)); g.fillRect(dx - 1.25f, 0.18f * h, 2.5f, 0.64f * h);

        const int tx = (int) (0.46f * w);
        g.setColour(juce::Colours::white); g.setFont(juce::Font(26.0f, juce::Font::bold));
        g.drawText("Switch Mode", tx, (int) (0.10f * h), (int) (0.52f * w), (int) (0.44f * h), juce::Justification::centredLeft, false);

        const bool eastern = getToggleState();
        juce::Font sub(15.5f, juce::Font::plain); g.setFont(sub);
        const juce::String a("Robotic"), b("Oriental");
        const float wa = sub.getStringWidthFloat(a), wb = sub.getStringWidthFloat(b), gap = 34.0f;
        const float y0 = 0.58f * h, hh = 0.26f * h; float x = (float) tx;
        g.setColour(eastern ? juce::Colour(0xff8c8c8c) : juce::Colours::white);
        g.drawText(a, (int) x, (int) y0, (int) wa + 2, (int) hh, juce::Justification::centredLeft, false);
        if (!eastern) { g.setColour(juce::Colour(0xffff2a2a)); g.fillRect(x, y0 + hh - 1.0f, wa, 2.0f); }
        const float ax = x + wa + gap * 0.5f, ay = y0 + hh * 0.5f;
        g.setColour(juce::Colour(0xff8c8c8c));
        g.drawLine(ax - 9.0f, ay, ax + 9.0f, ay, 1.4f);
        g.drawLine(ax - 9.0f, ay, ax - 5.0f, ay - 3.5f, 1.4f); g.drawLine(ax - 9.0f, ay, ax - 5.0f, ay + 3.5f, 1.4f);
        g.drawLine(ax + 9.0f, ay, ax + 5.0f, ay - 3.5f, 1.4f); g.drawLine(ax + 9.0f, ay, ax + 5.0f, ay + 3.5f, 1.4f);
        x += wa + gap;
        g.setColour(eastern ? juce::Colours::white : juce::Colour(0xff8c8c8c));
        g.drawText(b, (int) x, (int) y0, (int) wb + 2, (int) hh, juce::Justification::centredLeft, false);
        if (eastern) { g.setColour(juce::Colour(0xffff2a2a)); g.fillRect(x, y0 + hh - 1.0f, wb, 2.0f); }
    }
};


// ---------------------------------------------------------------------
//  Pages: TUNE (artwork), VOCAL, DELAY, REVERB
// ---------------------------------------------------------------------
using APVTS = juce::AudioProcessorValueTreeState;

class Knob final : public juce::Component
{
public:
    Knob(APVTS& s, const juce::String& id, const juce::String& text)
    {
        label.setText(text, juce::dontSendNotification); label.setJustificationType(juce::Justification::centred);
        label.setColour(juce::Label::textColourId, juce::Colour(0xffc9c9c9)); label.setFont(juce::Font(11.5f, juce::Font::bold));
        label.setInterceptsMouseClicks(false, false);
        slider.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag); slider.setTextBoxStyle(juce::Slider::TextBoxBelow, false, 66, 14);
        slider.setRotaryParameters(juce::MathConstants<float>::pi * 1.2f, juce::MathConstants<float>::pi * 2.8f, true);
        addAndMakeVisible(label); addAndMakeVisible(slider);
        att = std::make_unique<APVTS::SliderAttachment>(s, id, slider);
    }
    void resized() override { label.setBounds(0, 0, getWidth(), 14); slider.setBounds(0, 14, getWidth(), getHeight() - 14); }
private:
    juce::Label label; juce::Slider slider; std::unique_ptr<APVTS::SliderAttachment> att;
};

class ChoiceBox final : public juce::Component
{
public:
    ChoiceBox(APVTS& s, const juce::String& id, const juce::String& text, const juce::StringArray& items)
    {
        label.setText(text, juce::dontSendNotification); label.setColour(juce::Label::textColourId, juce::Colour(0xffc9c9c9)); label.setFont(juce::Font(11.5f, juce::Font::bold));
        label.setInterceptsMouseClicks(false, false);
        box.addItemList(items, 1); box.getProperties().set("icon", -1); box.setMouseCursor(juce::MouseCursor::PointingHandCursor);
        addAndMakeVisible(label); addAndMakeVisible(box);
        att = std::make_unique<APVTS::ComboBoxAttachment>(s, id, box);
    }
    void resized() override { label.setBounds(0, 0, getWidth(), 14); box.setBounds(0, 15, getWidth(), getHeight() - 15); }
private:
    juce::Label label; juce::ComboBox box; std::unique_ptr<APVTS::ComboBoxAttachment> att;
};

class Section final : public juce::Component
{
public:
    Section(APVTS& s, const juce::String& t, const juce::String& powerId, int columns) : state(s), title(t), cols(columns)
    {
        if (powerId.isNotEmpty())
        {
            power = std::make_unique<juce::ToggleButton>(); power->setMouseCursor(juce::MouseCursor::PointingHandCursor); addAndMakeVisible(*power);
            pa = std::make_unique<APVTS::ButtonAttachment>(s, powerId, *power);
        }
    }
    void knob(const juce::String& id, const juce::String& text) { knobs.push_back(std::make_unique<Knob>(state, id, text)); addAndMakeVisible(*knobs.back()); }
    void choice(const juce::String& id, const juce::String& text, const juce::StringArray& items) { choices.push_back(std::make_unique<ChoiceBox>(state, id, text, items)); addAndMakeVisible(*choices.back()); }
    void button(const juce::String& text, std::function<void()> fn)
    {
        auto b = std::make_unique<juce::TextButton>(text); b->onClick = std::move(fn);
        b->setColour(juce::TextButton::buttonColourId, juce::Colour(0xff7a0a12)); b->setColour(juce::TextButton::textColourOffId, juce::Colours::white);
        b->setMouseCursor(juce::MouseCursor::PointingHandCursor); addAndMakeVisible(*b); buttons.push_back(std::move(b));
    }
    void paint(juce::Graphics& g) override
    {
        const auto r = getLocalBounds().toFloat().reduced(1.0f);
        g.setColour(juce::Colour(0xff0d0d10)); g.fillRoundedRectangle(r, 10.0f);
        g.setColour(juce::Colour(0xffff2a2a).withAlpha(0.65f)); g.drawRoundedRectangle(r, 10.0f, 1.3f);
        g.setColour(juce::Colours::white); g.setFont(juce::Font(15.0f, juce::Font::bold));
        g.drawText(title, 14, 4, getWidth() - 90, 24, juce::Justification::centredLeft, false);
    }
    void resized() override
    {
        if (power) power->setBounds(getWidth() - 62, 7, 50, 20);
        const int pad = 8, top = 32, cw = (getWidth() - 2 * pad) / juce::jmax(1, cols), ch = 82;
        int i = 0, y = top;
        for (auto& k : knobs) { k->setBounds(pad + (i % cols) * cw, top + (i / cols) * ch, cw, ch); ++i; }
        if (!knobs.empty()) y = top + (((int) knobs.size() + cols - 1) / cols) * ch + 2;
        for (auto& c : choices) { c->setBounds(pad + 4, y, getWidth() - 2 * pad - 8, 44); y += 46; }
        if (!buttons.empty())
        {
            const int bw = (getWidth() - 2 * pad - 8 * ((int) buttons.size() - 1)) / (int) buttons.size(); int x = pad;
            for (auto& b : buttons) { b->setBounds(x, y + 2, bw, 30); x += bw + 8; }
        }
    }
private:
    APVTS& state; juce::String title; int cols;
    std::unique_ptr<juce::ToggleButton> power; std::unique_ptr<APVTS::ButtonAttachment> pa;
    std::vector<std::unique_ptr<Knob>> knobs; std::vector<std::unique_ptr<ChoiceBox>> choices; std::vector<std::unique_ptr<juce::TextButton>> buttons;
};

class TabButton final : public juce::Button
{
public:
    explicit TabButton(const juce::String& t) : juce::Button(t) { setClickingTogglesState(true); setRadioGroupId(4242); setMouseCursor(juce::MouseCursor::PointingHandCursor); }
    void paintButton(juce::Graphics& g, bool over, bool) override
    {
        const bool on = getToggleState(); const auto r = getLocalBounds().toFloat();
        if (on) { g.setColour(juce::Colour(0xff1a0709)); g.fillRect(r); }
        g.setColour(on ? juce::Colours::white : (over ? juce::Colour(0xffdddddd) : juce::Colour(0xff8f8f8f))); g.setFont(juce::Font(15.0f, juce::Font::bold));
        g.drawText(getName(), getLocalBounds(), juce::Justification::centred, false);
        if (on) { g.setColour(juce::Colour(0xffff2a2a)); g.fillRect(8.0f, r.getBottom() - 3.0f, r.getWidth() - 16.0f, 3.0f); }
    }
};

class TunePage final : public juce::Component
{
public:
    TunePage(ImproTuneAudioProcessor& p, const juce::Image& bg) : background(bg)
    {
        maqam.addItemList({"Rast","Bayati","Hijaz","Hijazkar","Kurd","Nahawand","Ajam","Sikah","Saba","Huzam","Nikriz","Nawa Athar","Suznak","Jiharkah","Farahfaza","Pentatonic Minor","Pentatonic Major"}, 1);
        tonic.addItemList({"Tonic C","Tonic C#","Tonic D","Tonic D#","Tonic E","Tonic F","Tonic F#","Tonic G","Tonic G#","Tonic A","Tonic A#","Tonic B"}, 1);
        layer.addItemList({"Auto","Layer 1 (Low)","Layer 2 (Mid)","Layer 3 (High)"}, 1);
        maqam.getProperties().set("icon", 0); tonic.getProperties().set("icon", 1); layer.getProperties().set("icon", -1);
        for (auto* c : {&maqam, &tonic, &layer}) c->setMouseCursor(juce::MouseCursor::PointingHandCursor);
        tuneOn.setMouseCursor(juce::MouseCursor::PointingHandCursor);
        addAndMakeVisible(maqam); addAndMakeVisible(tonic); addAndMakeVisible(mode); addAndMakeVisible(layer); addAndMakeVisible(tuneOn);
        layerLabel.setText("LAYER", juce::dontSendNotification); layerLabel.setColour(juce::Label::textColourId, juce::Colour(0xffc9c9c9)); layerLabel.setFont(juce::Font(11.5f, juce::Font::bold));
        layerLabel.setInterceptsMouseClicks(false, false); addAndMakeVisible(layerLabel);
        retune = std::make_unique<Knob>(p.state, "retuneMs", "ORIENTAL RETUNE"); addAndMakeVisible(*retune);
        a = std::make_unique<APVTS::ComboBoxAttachment>(p.state, "maqam", maqam);
        t = std::make_unique<APVTS::ComboBoxAttachment>(p.state, "tonic", tonic);
        l = std::make_unique<APVTS::ComboBoxAttachment>(p.state, "layer", layer);
        m = std::make_unique<APVTS::ButtonAttachment>(p.state, "oriental", mode);
        o = std::make_unique<APVTS::ButtonAttachment>(p.state, "tuneOn", tuneOn);
    }
    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colours::black);
        if (background.isValid()) { g.setImageResamplingQuality(juce::Graphics::highResamplingQuality); g.drawImage(background, getLocalBounds().toFloat(), juce::RectanglePlacement::stretchToFit); }
    }
    void resized() override
    {
        maqam.setBounds(39, 190, 323, 62); tonic.setBounds(397, 190, 324, 62); mode.setBounds(201, 287, 357, 82);
        layerLabel.setBounds(24, 378, 120, 14); layer.setBounds(24, 394, 160, 34); tuneOn.setBounds(196, 402, 56, 22);
        retune->setBounds(630, 372, 110, 80);
    }
private:
    juce::Image background; juce::ComboBox maqam, tonic, layer; ModeButton mode; juce::ToggleButton tuneOn; juce::Label layerLabel; std::unique_ptr<Knob> retune;
    std::unique_ptr<APVTS::ComboBoxAttachment> a, t, l; std::unique_ptr<APVTS::ButtonAttachment> m, o;
};

class VocalPage final : public juce::Component
{
public:
    explicit VocalPage(APVTS& s)
        : pre(s, "PRE-TUNE COMPRESSOR", "preOn", 3), comp(s, "COMPRESSOR", "compOn", 3), ds(s, "DE-ESSER", "dsOn", 3),
          eq(s, "EQ", "eqOn", 4), clip(s, "CLIPPER", "clipOn", 2), lim(s, "LIMITER", "limOn", 2)
    {
        pre.knob("preThresh", "Threshold"); pre.knob("preRatio", "Ratio"); pre.knob("preAtt", "Attack"); pre.knob("preRel", "Release"); pre.knob("preMakeup", "Makeup");
        comp.knob("compThresh", "Threshold"); comp.knob("compRatio", "Ratio"); comp.knob("compAtt", "Attack"); comp.knob("compRel", "Release"); comp.knob("compMakeup", "Makeup");
        ds.knob("dsFreq", "Frequency"); ds.knob("dsThresh", "Threshold"); ds.knob("dsAmount", "Amount");
        eq.knob("eqLowCut", "Low Cut"); eq.knob("eqLowG", "Low dB"); eq.knob("eqM1F", "Mid 1 Hz"); eq.knob("eqM1G", "Mid 1 dB");
        eq.knob("eqM2F", "Mid 2 Hz"); eq.knob("eqM2G", "Mid 2 dB"); eq.knob("eqHiG", "High dB");
        clip.knob("clipDrive", "Drive"); clip.knob("clipCeil", "Ceiling"); lim.knob("limCeil", "Ceiling"); lim.knob("limRel", "Release");
        for (auto* c : {&pre, &comp, &ds, &eq, &clip, &lim}) addAndMakeVisible(*c);
    }
    void resized() override
    {
        pre.setBounds(10, 10, 240, 200); comp.setBounds(260, 10, 240, 200); ds.setBounds(510, 10, 240, 200);
        eq.setBounds(10, 220, 480, 200); clip.setBounds(500, 220, 250, 100); lim.setBounds(500, 326, 250, 100);
    }
    void paint(juce::Graphics& g) override { g.fillAll(juce::Colour(0xff050506)); }
private:
    Section pre, comp, ds, eq, clip, lim;
};

class DelayPage final : public juce::Component
{
public:
    DelayPage(ImproTuneAudioProcessor& p)
        : dly(p.state, "DELAY", "dlyOn", 4), rep(p.state, "REPEAT LAST (up to 2 s)", "", 2)
    {
        dly.knob("dlyPan", "In Pan"); dly.knob("dlyVol", "In Volume"); dly.knob("dlyFb", "Fb Volume"); dly.knob("dlyCut", "Fb Cut");
        dly.knob("dlyTime", "Time"); dly.knob("dlyOff", "Offset"); dly.knob("dlyDry", "Dry Volume");
        dly.choice("dlyMode", "FEEDBACK MODE", {"Normal", "Invert", "Ping Pong"});
        rep.knob("repLen", "Capture"); rep.knob("repSpeed", "Speed"); rep.knob("repCount", "Repeats"); rep.knob("repWet", "Wet Level");
        rep.button("REPEAT", [&p] { p.requestRepeat(); }); rep.button("STOP", [&p] { p.requestStopRepeat(); });
        addAndMakeVisible(dly); addAndMakeVisible(rep);
    }
    void resized() override { dly.setBounds(10, 10, 480, 290); rep.setBounds(500, 10, 250, 290); }
    void paint(juce::Graphics& g) override { g.fillAll(juce::Colour(0xff050506)); }
private:
    Section dly, rep;
};

class ReverbPage final : public juce::Component
{
public:
    explicit ReverbPage(APVTS& s) : rv(s, "REVERB", "rvOn", 5)
    {
        rv.knob("rvLowCut", "Low Cut"); rv.knob("rvHighCut", "High Cut"); rv.knob("rvPre", "Pre-delay"); rv.knob("rvSize", "Room Size"); rv.knob("rvDiff", "Diffusion");
        rv.knob("rvDecay", "Decay"); rv.knob("rvDamp", "High Damping"); rv.knob("rvDry", "Dry"); rv.knob("rvWet", "Reverb");
        rv.choice("rvColor", "COLOR", {"Flat", "Warm", "Bright", "Dark"}); rv.choice("rvMode", "MODE  (Insert = in series after the delay, Send = parallel from the vocal)", {"Insert", "Send"});
        addAndMakeVisible(rv);
    }
    void resized() override { rv.setBounds(10, 10, 740, 330); }
    void paint(juce::Graphics& g) override { g.fillAll(juce::Colour(0xff050506)); }
private:
    Section rv;
};

class ImproTuneEditor final : public juce::AudioProcessorEditor
{
public:
    explicit ImproTuneEditor(ImproTuneAudioProcessor& p) : AudioProcessorEditor(p)
    {
        background = juce::ImageFileFormat::loadFrom(kBackgroundJpg, sizeof(kBackgroundJpg));
        setLookAndFeel(&look);
        tune = std::make_unique<TunePage>(p, background); vocal = std::make_unique<VocalPage>(p.state);
        delay = std::make_unique<DelayPage>(p); reverb = std::make_unique<ReverbPage>(p.state);
        const char* names[4] = {"TUNE", "VOCAL", "DELAY", "REVERB"};
        for (int i = 0; i < 4; ++i)
        {
            tabs[(size_t) i] = std::make_unique<TabButton>(names[i]); addAndMakeVisible(*tabs[(size_t) i]);
            tabs[(size_t) i]->onClick = [this, i] { showPage(i); };
        }
        for (auto* c : {(juce::Component*) tune.get(), (juce::Component*) vocal.get(), (juce::Component*) delay.get(), (juce::Component*) reverb.get()}) addChildComponent(c);
        setSize(760, 495); setResizable(false, false);
        tabs[0]->setToggleState(true, juce::dontSendNotification); showPage(0);
    }
    ~ImproTuneEditor() override { setLookAndFeel(nullptr); }
    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colour(0xff050506));
        g.setColour(juce::Colour(0xff0b0b0e)); g.fillRect(0, 0, getWidth(), 34);
        g.setColour(juce::Colour(0xffff2a2a)); g.fillRect(0, 33, getWidth(), 2);
        g.setColour(juce::Colours::white); g.setFont(juce::Font(16.0f, juce::Font::bold | juce::Font::italic));
        g.drawText("IMPRO-TUNE", 14, 0, 140, 34, juce::Justification::centredLeft, false);
    }
    void resized() override
    {
        const int tw = 110;
        for (int i = 0; i < 4; ++i) tabs[(size_t) i]->setBounds(getWidth() - 4 * tw - 10 + i * tw, 0, tw, 33);
        for (auto* c : {(juce::Component*) tune.get(), (juce::Component*) vocal.get(), (juce::Component*) delay.get(), (juce::Component*) reverb.get()}) c->setBounds(0, 35, 760, 461);
    }
private:
    void showPage(int i)
    {
        tune->setVisible(i == 0); vocal->setVisible(i == 1); delay->setVisible(i == 2); reverb->setVisible(i == 3);
    }
    juce::Image background; ImproLook look;
    std::array<std::unique_ptr<TabButton>, 4> tabs;
    std::unique_ptr<TunePage> tune; std::unique_ptr<VocalPage> vocal; std::unique_ptr<DelayPage> delay; std::unique_ptr<ReverbPage> reverb;
};
juce::AudioProcessorEditor* ImproTuneAudioProcessor::createEditor(){return new ImproTuneEditor(*this);}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter(){return new ImproTuneAudioProcessor();}
#endif // IMPRO_ENGINE_ONLY
