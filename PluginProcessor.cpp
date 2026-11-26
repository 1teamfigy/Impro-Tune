#include <JuceHeader.h>
#include <array>
#include <cmath>
#include <vector>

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
    void prepareToPlay(double sampleRate,int) override
    {
        sr=sampleRate; history.assign(2048,0.0f); ordered.assign(2048,0.0f); hw=0; phaseAcc=0.0; delay.assign((size_t)getTotalNumOutputChannels(),std::vector<float>(8192,0.0f));
        write=0; ratio=target=1.0;
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& l) const override
    {
        auto in=l.getMainInputChannelSet(), out=l.getMainOutputChannelSet();
        return (in==juce::AudioChannelSet::mono() || in==juce::AudioChannelSet::stereo()) && out==juce::AudioChannelSet::stereo();
    }
    double nearestScale(double midi,int mode,int tonicIndex)
    {
        static const std::array<std::array<int,7>,15> scales {{
          {{0,200,350,500,700,900,1050}},{{0,150,300,500,700,850,1000}},
          {{0,100,400,500,700,800,1100}},{{0,100,400,500,700,800,1050}},
          {{0,100,300,500,700,800,1000}},{{0,200,300,500,700,800,1100}},
          {{0,200,400,500,700,900,1100}},{{0,150,350,500,700,850,1050}},
          {{0,150,300,450,700,800,1050}},{{0,150,350,500,650,850,1000}},
          {{0,200,300,600,700,900,1000}},{{0,100,400,500,700,800,1100}},
          {{0,200,350,500,700,900,1000}},{{0,200,400,500,700,900,1050}},
          {{0,200,300,500,700,800,1050}}
        }};
        const double rel=midi-tonicIndex;
        const int oct=(int)std::floor(rel/12.0);
        double best=midi,err=1e9;
        for(int o=oct-1;o<=oct+1;++o) for(int s:scales[(size_t)juce::jlimit(0,14,mode)])
        {
            double c=tonicIndex+o*12.0+s/100.0, e=std::abs(c-midi);
            if(e<err){err=e;best=c;}
        }
        return best;
    }
    double detect()
    {
        const int N=(int)history.size();
        for(int i=0;i<N;++i) ordered[(size_t)i]=history[(size_t)((hw+i)%N)];
        int bestLag=0; double best=0.0;
        int minLag=(int)(sr/1000.0), maxLag=juce::jmin(N/2,(int)(sr/75.0));
        for(int lag=minLag;lag<=maxLag;++lag)
        {
            double cross=0,energy=0;
            for(int i=0;i<N-lag;i+=2){double a=ordered[(size_t)i],b=ordered[(size_t)(i+lag)];cross+=a*b;energy+=a*a+b*b;}
            double score=energy>1e-12?2.0*cross/energy:0.0;
            if(score>best){best=score;bestLag=lag;}
        }
        return (bestLag>0 && best>0.55)?sr/bestLag:0.0;
    }
    float read(int ch,double d) const
    {
        const auto& b=delay[(size_t)ch]; double pos=write-d;
        while(pos<0)pos+=8192; while(pos>=8192)pos-=8192;
        int a=(int)pos, z=(a+1)%8192; float f=(float)(pos-a);
        return b[(size_t)a]+f*(b[(size_t)z]-b[(size_t)a]);
    }
    void processBlock(juce::AudioBuffer<float>& b,juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        int channels=juce::jmin(b.getNumChannels(),(int)delay.size());
        int mode=(int)state.getRawParameterValue("maqam")->load();
        int tonic=(int)state.getRawParameterValue("tonic")->load();
        bool oriental=state.getRawParameterValue("oriental")->load()>0.5f;
        const double smoothing=oriental?juce::jmax(1.0,sr*0.035):1.0;
        for(int i=0;i<b.getNumSamples();++i)
        {
            float mono=0; for(int c=0;c<channels;++c)mono+=b.getReadPointer(c)[i];
            mono/=juce::jmax(1,channels);
            history[(size_t)hw]=mono; hw=(hw+1)%(int)history.size();
            if((++analysisCounter%256)==0)
            {
                double hz=detect();
                if(hz>0){double midi=69.0+12.0*std::log2(hz/440.0); double q=nearestScale(midi,mode,tonic); target=std::pow(2.0,(q-midi)/12.0); target=juce::jlimit(0.80,1.25,target);}
                else target=1.0;
            }
            ratio+=(target-ratio)/smoothing;
            for(int c=0;c<channels;++c)
            {
                float in=b.getReadPointer(c)[i]; delay[(size_t)c][(size_t)write]=in;
                double shift=std::abs(1.0-ratio);
                if(c==0){phaseAcc+=(1.0-ratio)/(sr*0.025); phaseAcc-=std::floor(phaseAcc);}
                if(shift<0.001)b.getWritePointer(c)[i]=in;
                else
                {
                    double range=sr*0.025, phase=phaseAcc;
                    double p2=std::fmod(phase+0.5,1.0);
                    double d1=32.0+phase*range,d2=32.0+p2*range;
                    float x=read(c,d1),y=read(c,d2);
                    float w=0.5f-0.5f*std::cos((float)(phase*juce::MathConstants<double>::twoPi));
                    b.getWritePointer(c)[i]=x*w+y*(1.0f-w);
                }
            }
            write=(write+1)%8192;
        }
        if(getTotalNumInputChannels()==1 && b.getNumChannels()>1)b.copyFrom(1,0,b,0,0,b.getNumSamples());
    }
    void getStateInformation(juce::MemoryBlock& d) override { auto x=state.copyState().createXml(); copyXmlToBinary(*x,d); }
    void setStateInformation(const void* d,int n) override { std::unique_ptr<juce::XmlElement>x(getXmlFromBinary(d,n)); if(x)state.replaceState(juce::ValueTree::fromXml(*x)); }
private:
    double sr=44100,ratio=1,target=1; int write=0,analysisCounter=0,hw=0; double phaseAcc=0.0;
    std::vector<float> history,ordered; std::vector<std::vector<float>> delay;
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
