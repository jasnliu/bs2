"""Download public research originals/read-only database; never overwrite mismatched bytes."""
import hashlib, os, urllib.request
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def fetch(name,url,digest):
    dst=root/'data/wjd/raw'/name; dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        if hashlib.file_digest(dst.open('rb'),'sha256').hexdigest()!=digest: raise ValueError(f'{dst} differs; refusing to replace')
        return
    tmp=dst.with_suffix(dst.suffix+'.part')
    try:
        with urllib.request.urlopen(url,timeout=90) as inp,tmp.open('xb') as out:
            while block:=inp.read(1<<20):out.write(block)
        if hashlib.file_digest(tmp.open('rb'),'sha256').hexdigest()!=digest:raise ValueError(f'checksum {name}')
        os.replace(tmp,dst)
    finally:
        if tmp.exists():tmp.unlink()
IA='JV-1875-1925-QmdXJBTH8pWGsBKhxTjASe6utVx4ro8f9MCHzVugWGL16U.mp3'
SOURCES={
'wjazzd.db':('https://jazzomat.hfm-weimar.de/download/downloads/wjazzd.db','af6a0d9debf042c3581565bd75baad591d32e166cd2ec7298519883de614bf12'),
'showcase.wav':('https://raw.githubusercontent.com/dfg-isad/ismir_2018_instrument_recognition/e494b094a4cd2aa2588e0cb8ee384f254eea8b35/audio/all_audio.wav','0dc3727ef7eb7f40fca42fd0f1aa2d163272fec133c0b249a59feb2572633687'),
'anthropology.wav':('https://raw.githubusercontent.com/jakobabesser/walking_bass_transcription_dnn/2de16161344f8014864f2f2f9b0fbfadeace7136/data/ArtPepper_Anthropology_Excerpt.wav','6c8fbcddc198165349a581b1cada9708299edfb59ac48b91fc95f8b7d2816c52'),
'test_sisa.wav':('https://raw.githubusercontent.com/jazzomat/python/0cf8423abf0544afcece1ea08a3741ad23f0378b/pymus/pymus/test/data/test_sisa.wav','021fa31706f8db6c6a9c3db5160bfc509af530d26d0a14e03cc4ea8c6c1372a3'),
'gut-bucket.mp3':('https://archive.org/download/78_11543-Gut-bucket-blues/11543-Gut-bucket-blues.mp3','8cbaef16ef9311658a453d1629374ca9d7fda0c791f014e70fd20aeb43cbe5ea'),
'my-heart.mp3':(f'https://archive.org/download/{IA}/{IA}','e4d1581ddc7eba9d207498bb6954d9ba3fb5a8ff7281ce1ddcb8c18720467380')}
SOURCES['audiolabs/CliffordBrown_Jordu_PREFINAL_input.mp3']=('https://www.audiolabs-erlangen.de/content/resources/MIR/00_2017-ICASSP-SoloVoiceEnhancement/CliffordBrown_Jordu_PREFINAL_input.mp3','f4ea79f4a8ba037cb04afeb8e14e77d7892d3b2619bd9ab7ae1aa0464b5d2f20')
SOURCES['audiolabs/CliffordBrown_Jordu_PREFINAL_output.mp3']=('https://www.audiolabs-erlangen.de/content/resources/MIR/00_2017-ICASSP-SoloVoiceEnhancement/CliffordBrown_Jordu_PREFINAL_output.mp3','05f00d8ad3249412b2ea3168ea93f49273b398cbe473f5de1f09f0759a3181f5')
SOURCES['audiolabs/JohnColtrane_BlueTrain_PREFINAL_input.mp3']=('https://www.audiolabs-erlangen.de/content/resources/MIR/00_2017-ICASSP-SoloVoiceEnhancement/JohnColtrane_BlueTrain_PREFINAL_input.mp3','5f3cbd4a365ce9751027569d2370af98796a523c3994631d19f51d8485ac27d5')
SOURCES['audiolabs/JohnColtrane_BlueTrain_PREFINAL_output.mp3']=('https://www.audiolabs-erlangen.de/content/resources/MIR/00_2017-ICASSP-SoloVoiceEnhancement/JohnColtrane_BlueTrain_PREFINAL_output.mp3','321c33143b5b9901149ff675841ec93c91f93c2d8c086ce39f821fe88b69b36f')
SOURCES['audiolabs/CurtisFuller_BlueTrain_PREFINAL_input.mp3']=('https://www.audiolabs-erlangen.de/content/resources/MIR/00_2017-ICASSP-SoloVoiceEnhancement/CurtisFuller_BlueTrain_PREFINAL_input.mp3','213405f62e01641219d83b86907004886bd5d701064650e6b0fe42bebd3aff18')
SOURCES['audiolabs/CurtisFuller_BlueTrain_PREFINAL_output.mp3']=('https://www.audiolabs-erlangen.de/content/resources/MIR/00_2017-ICASSP-SoloVoiceEnhancement/CurtisFuller_BlueTrain_PREFINAL_output.mp3','461cd550e3bc54aea8403baab7ffe11a9b5d4e04f09dd8e5ece938f901e56584')
SOURCES['audiolabs/SidneyBechet_Summertime_PREFINAL_input.mp3']=('https://www.audiolabs-erlangen.de/content/resources/MIR/00_2017-ICASSP-SoloVoiceEnhancement/SidneyBechet_Summertime_PREFINAL_input.mp3','e323291f6c5898225cafb31c2ca9bfb9b6e54ab10fb1b7c162a2dabf96987d43')
SOURCES['audiolabs/SidneyBechet_Summertime_PREFINAL_output.mp3']=('https://www.audiolabs-erlangen.de/content/resources/MIR/00_2017-ICASSP-SoloVoiceEnhancement/SidneyBechet_Summertime_PREFINAL_output.mp3','57e65d2cb8e03603f1ca758f303ed297ee2e9b138af19dedc1520169a9ba3206')
SOURCES['official-tuning.csv']=('https://raw.githubusercontent.com/jazzomat/raw_data/2ef28e369d82a8212ae36cd545e8ea0960bcf30f/wjazzd_v_1_2/pandas_dataframes_csv/df_solos.csv','5966285050ddca44be8e5c480361b297f9a48e36ecbf842626bc05c14683c791')
if __name__=='__main__':
    for n,(u,h) in SOURCES.items():fetch(n,u,h)
