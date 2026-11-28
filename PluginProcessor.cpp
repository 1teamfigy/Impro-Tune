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

static const ScaleDef kScales[15] = {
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
    {"Farahfaza",  8, {0,200,300,500,700,800,1000,1100},      0}
};

inline double nearestNote(double midi, int mode, int tonicPc)
{
    const ScaleDef& s = kScales[std::max(0, std::min(14, mode))];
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
        tauMax = (int) (fsd / 70.0) + 2;
        tauMin = std::max(2, (int) (fsd / 1100.0));
        hop = std::max(32, (int) (0.0043 * fs));
        ring.assign(R, 0.0f);
        lin.assign((size_t) (Wmax + tauMax + 4), 0.0f);
        dif.assign((size_t) tauMax + 3, 0.0f);
        cm = dif;
        reset();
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
    int D = 4, tauMax = 160, tauMin = 10, hop = 200, rpos = 0, accN = 0, hopCnt = 0, missed = 0;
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
        alpha = 1.0 - std::exp(-1.0 / ((eastern ? 0.020 : 0.002) * fs));
        xfInc = 1.0 / (0.003 * fs);
        kSmooth = (float) (1.0 - std::exp(-1.0 / (0.0015 * fs)));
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
    float kSmooth = 0.02f; double prevMed = 0.0; bool haveMed = false;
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

#ifndef IMPRO_ENGINE_ONLY
#include <JuceHeader.h>

class ImproTuneAudioProcessor final : public juce::AudioProcessor
{
public:
    juce::AudioProcessorValueTreeState state;
    static juce::AudioProcessorValueTreeState::ParameterLayout makeParams()
    {
        juce::StringArray maqams {"Rast","Bayati","Hijaz","Hijazkar","Kurd","Nahawand","Ajam","Sikah","Saba","Huzam","Nikriz","Nawa Athar","Suznak","Jiharkah","Farahfaza"};
        juce::StringArray tonics {"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
        juce::AudioProcessorValueTreeState::ParameterLayout p;
        p.add(std::make_unique<juce::AudioParameterChoice>("maqam","Maqam",maqams,0));
        p.add(std::make_unique<juce::AudioParameterChoice>("tonic","Tonic",tonics,0));
        p.add(std::make_unique<juce::AudioParameterBool>("oriental","Oriental",false));
        return p;
    }

    ImproTuneAudioProcessor() : AudioProcessor(BusesProperties().withInput("Input",juce::AudioChannelSet::stereo(),true).withOutput("Output",juce::AudioChannelSet::stereo(),true)), state(*this,nullptr,"STATE",makeParams())
    {
        pMaqam=state.getRawParameterValue("maqam"); pTonic=state.getRawParameterValue("tonic"); pEastern=state.getRawParameterValue("oriental");
    }
    const juce::String getName() const override { return "Impro-Tune"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int,const juce::String&) override {}
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;
    void prepareToPlay(double sampleRate,int) override { engine.prepare(sampleRate,2); }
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
        if(chans<1||n<1) return;
        if(getTotalNumInputChannels()==1 && chans>1) b.copyFrom(1,0,b,0,0,n);
        engine.setParams((int)pMaqam->load(), (int)pTonic->load(), pEastern->load()>0.5f);
        float* ptr[2]={ b.getWritePointer(0), chans>1 ? b.getWritePointer(1) : nullptr };
        engine.process(ptr, juce::jmin(2,chans), n);
    }
    void getStateInformation(juce::MemoryBlock& d) override { auto x=state.copyState().createXml(); copyXmlToBinary(*x,d); }
    void setStateInformation(const void* d,int n) override { std::unique_ptr<juce::XmlElement>x(getXmlFromBinary(d,n)); if(x)state.replaceState(juce::ValueTree::fromXml(*x)); }
private:
    impro::Engine engine;
    std::atomic<float> *pMaqam=nullptr, *pTonic=nullptr, *pEastern=nullptr;
};
class ImproTuneEditor final : public juce::AudioProcessorEditor
{
public:
    explicit ImproTuneEditor(ImproTuneAudioProcessor& p):AudioProcessorEditor(p),proc(p)
    {
        setSize(350,240); setResizable(false,false);
        maqam.addItemList({"Rast","Bayati","Hijaz","Hijazkar","Kurd","Nahawand","Ajam","Sikah","Saba","Huzam","Nikriz","Nawa Athar","Suznak","Jiharkah","Farahfaza"},1);
        tonic.addItemList({"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"},1);
        addAndMakeVisible(maqam);addAndMakeVisible(tonic);addAndMakeVisible(mode);
        mode.setClickingTogglesState(true);mode.setButtonText("RAI / STAIFI");
        mode.setColour(juce::TextButton::buttonColourId,juce::Colour(0xff168b82));
        mode.setColour(juce::TextButton::textColourOffId,juce::Colours::white);
        a=std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(proc.state,"maqam",maqam);
        t=std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(proc.state,"tonic",tonic);
        m=std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(proc.state,"oriental",mode);
        mode.onClick=[this]{mode.setButtonText(mode.getToggleState()?"ORIENTAL":"RAI / STAIFI");};
    }
    void paint(juce::Graphics& g) override
    {
        g.fillAll(juce::Colour(0xff15191f));g.setColour(juce::Colours::white);
        g.setFont(juce::Font(27.0f,juce::Font::bold));g.drawText("Impro-Tune",0,20,getWidth(),40,juce::Justification::centred);
        g.setColour(juce::Colour(0xffc5cbd3));g.setFont(13.0f);
        g.drawText("MAQAM",28,82,100,18,juce::Justification::left);
        g.drawText("TONIC",28,140,100,18,juce::Justification::left);
    }
    void resized() override {maqam.setBounds(28,102,294,30);tonic.setBounds(28,160,294,30);mode.setBounds(28,202,294,30);}
private:
    ImproTuneAudioProcessor& proc;juce::ComboBox maqam,tonic;juce::TextButton mode;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment>a,t;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment>m;
};
juce::AudioProcessorEditor* ImproTuneAudioProcessor::createEditor(){return new ImproTuneEditor(*this);}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter(){return new ImproTuneAudioProcessor();}
#endif // IMPRO_ENGINE_ONLY
