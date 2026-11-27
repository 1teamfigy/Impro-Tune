// =====================================================================
//  Impro-Tune DSP engine (no JUCE dependency, so it can be unit-tested)
// =====================================================================
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace impro
{
// Maqam scales as cents above the tonic (24-EDO quarter-tone grid, the
// standard used by Arabic keyboards). "shift" moves the real root away from
// the written tonic (Sikah/Huzam sit on E-half-flat = written E minus 50c).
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

// nearest scale note (MIDI units, A4 = 69, C = pitch class 0)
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
//  YIN pitch tracker running on a ~11 kHz decimated copy (cheap, robust
//  against octave errors, sub-sample accurate).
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
        lin.assign((size_t) (W + tauMax + 4), 0.0f);
        dif.assign((size_t) tauMax + 3, 0.0f);
        cm = dif;
        rpos = 0; acc = 0.0; accN = 0; hopCnt = 0;
        isVoiced = false; f0 = 0.0; period = 0.0;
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
private:
    void analyse()
    {
        const int total = W + tauMax;
        for (int i = 0; i < total; ++i)
            lin[(size_t) i] = ring[(size_t) ((unsigned) (rpos - total + i) & (R - 1))];
        double e = 0.0;
        for (int i = total - W; i < total; ++i) e += (double) lin[(size_t) i] * lin[(size_t) i];
        if (std::sqrt(e / W) < 0.0025) { isVoiced = false; return; }   // gate ~ -52 dBFS

        for (int tau = 1; tau <= tauMax; ++tau)
        {
            const float* a = lin.data() + (total - W); const float* b = lin.data() + (total - W - tau); float s = 0.0f;
            for (int j = 0; j < W; ++j) { const float d = a[j] - b[j]; s += d * d; }
            dif[(size_t) tau] = s;
        }
        cm[0] = 1.0f; double run = 0.0;
        for (int tau = 1; tau <= tauMax; ++tau)
        {
            run += dif[(size_t) tau];
            cm[(size_t) tau] = run > 1e-12 ? (float) (dif[(size_t) tau] * tau / run) : 1.0f;
        }
        int best = -1;
        for (int tau = tauMin; tau < tauMax; ++tau)
            if (cm[(size_t) tau] < 0.18f)
            {
                while (tau + 1 < tauMax && cm[(size_t) tau + 1] < cm[(size_t) tau]) ++tau;
                best = tau; break;
            }
        if (best < 0)
        {
            int mi = tauMin;
            for (int tau = tauMin; tau < tauMax; ++tau) if (cm[(size_t) tau] < cm[(size_t) mi]) mi = tau;
            if (cm[(size_t) mi] < 0.25f) best = mi;
        }
        if (best < 0) { isVoiced = false; return; }
        double ti = best;
        if (best > 1 && best < tauMax - 1)
        {
            const double a = cm[(size_t) best - 1], b = cm[(size_t) best], c = cm[(size_t) best + 1];
            const double den = a - 2.0 * b + c;
            if (std::fabs(den) > 1e-12) ti += std::max(-1.0, std::min(1.0, 0.5 * (a - c) / den));
        }
        f0 = fsd / ti; period = ti * D; isVoiced = true;
    }
    static constexpr int R = 1024, W = 256;
    double fs = 44100.0, fsd = 11025.0, acc = 0.0, f0 = 0.0, period = 0.0;
    int D = 4, tauMax = 160, tauMin = 10, hop = 256, rpos = 0, accN = 0, hopCnt = 0;
    bool isVoiced = false;
    std::vector<float> ring, lin, dif, cm;
};

// ---------------------------------------------------------------------
//  Pitch-synchronous shifter: one read head whose delay drifts at (1-ratio);
//  when it leaves its window it jumps by a whole number of pitch periods
//  and cross-fades, so old/new waveforms are in phase -> no clicks/comb.
// ---------------------------------------------------------------------
class Engine
{
public:
    void prepare(double sampleRate, int channels)
    {
        fs = sampleRate; nch = std::max(1, std::min(2, channels));
        for (auto& b : buf) b.assign(B, 0.0f);
        trk.prepare(fs);
        reset();
        setParams(mode, tonic, oriental, true);
    }
    void reset()
    {
        for (auto& b : buf) std::fill(b.begin(), b.end(), 0.0f);
        w = 0; ratio = 1.0; ratioTarget = 1.0; Pest = fs * 0.008;
        dA = dB = lo() + 0.5 * Pest; xfading = false; xf = 1.0;
        unvoiced = 0; haveHeld = false; histN = 0; hIdx = 0;
    }
    void setParams(int m, int t, bool orient, bool force = false)
    {
        if (!force && m == mode && t == tonic && orient == oriental) return;
        if (m != mode || t != tonic) haveHeld = false;
        mode = m; tonic = t; oriental = orient;
        alpha = 1.0 - std::exp(-1.0 / ((orient ? 0.035 : 0.003) * fs));
        xfInc = 1.0 / (0.003 * fs);
    }
    void process(float* const* ch, int channels, int n)
    {
        const int nc = std::min(channels, nch);
        for (int i = 0; i < n; ++i)
        {
            float mono = 0.0f;
            for (int c = 0; c < nc; ++c) { buf[(size_t) c][(size_t) w] = ch[c][i]; mono += ch[c][i]; }
            mono /= (float) nc;
            if (trk.push(mono)) onEstimate();

            ratio += alpha * (ratioTarget - ratio);
            if (std::fabs(ratio - 1.0) > 1e-5)
            {
                const double step = 1.0 - ratio;
                dA += step; if (xfading) dB += step;
                if (!xfading)
                {
                    const double P = std::max(fs / 1100.0, std::min(fs / 70.0, Pest));
                    const double L = lo(), H = L + P + 0.001 * fs;
                    if (dA < L)      jump(dA + std::ceil((L - dA) / P) * P);
                    else if (dA > H) jump(dA - std::ceil((dA - H) / P) * P);
                }
            }
            if (xfading) { xf += xfInc; if (xf >= 1.0) { xf = 1.0; xfading = false; } }

            for (int c = 0; c < nc; ++c)
            {
                const float a = read(buf[(size_t) c].data(), dA);
                ch[c][i] = xfading ? (read(buf[(size_t) c].data(), dB) * (1.0f - (float) xf) + a * (float) xf) : a;
            }
            w = (w + 1) & M;
        }
    }
    void forceRatio(double r) { forced = r; }   // test hook (<=0 disables)
    double currentRatio() const { return ratio; }
    double lastHz() const { return trk.voiced() ? trk.hz() : 0.0; }
    double currentDelay() const { return dA; }
private:
    double lo() const { return 0.002 * fs; }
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
        if (trk.voiced())
        {
            unvoiced = 0;
            const double m = 69.0 + 12.0 * std::log2(trk.hz() / 440.0);
            hist[(size_t) hIdx] = m; hIdx = (hIdx + 1) % 3; histN = std::min(3, histN + 1);
            double med = m;
            if (histN == 3) { std::array<double,3> s = hist; std::sort(s.begin(), s.end()); med = s[1]; }
            double cand = nearestNote(med, mode, tonic);
            if (haveHeld && std::fabs(cand - held) > 1e-6)
            {
                const double dHeld = std::fabs(med - held), dCand = std::fabs(med - cand);
                if (dCand + 0.20 > dHeld && dHeld < 1.5) cand = held;     // 20-cent hysteresis
            }
            held = cand; haveHeld = true;
            const double semis = std::max(-1.6, std::min(1.6, held - med));
            ratioTarget = std::pow(2.0, semis / 12.0);
            Pest = trk.periodSamples();
        }
        else
        {
            if (++unvoiced >= 3) ratioTarget = 1.0;
            if (unvoiced >= 40) { haveHeld = false; histN = 0; }
        }
    }
    static constexpr int B = 1 << 14, M = B - 1;
    double fs = 44100.0, ratio = 1.0, ratioTarget = 1.0, alpha = 0.01, xfInc = 0.01, Pest = 350.0;
    double dA = 100.0, dB = 100.0, xf = 1.0, held = 0.0, forced = 0.0;
    int nch = 2, w = 0, mode = 0, tonic = 0, unvoiced = 0, histN = 0, hIdx = 0;
    bool oriental = false, xfading = false, haveHeld = false;
    std::array<double,3> hist {{0.0,0.0,0.0}};
    std::array<std::vector<float>,2> buf;
    PitchTracker trk;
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

    ImproTuneAudioProcessor() : AudioProcessor(BusesProperties().withInput("Input",juce::AudioChannelSet::stereo(),true).withOutput("Output",juce::AudioChannelSet::stereo(),true)), state(*this,nullptr,"STATE",makeParams()) {}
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
        engine.setParams((int)state.getRawParameterValue("maqam")->load(),
                         (int)state.getRawParameterValue("tonic")->load(),
                         state.getRawParameterValue("oriental")->load()>0.5f);
        float* ptr[2]={ b.getWritePointer(0), chans>1 ? b.getWritePointer(1) : nullptr };
        engine.process(ptr, juce::jmin(2,chans), n);
    }
    void getStateInformation(juce::MemoryBlock& d) override { auto x=state.copyState().createXml(); copyXmlToBinary(*x,d); }
    void setStateInformation(const void* d,int n) override { std::unique_ptr<juce::XmlElement>x(getXmlFromBinary(d,n)); if(x)state.replaceState(juce::ValueTree::fromXml(*x)); }
private:
    impro::Engine engine;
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
