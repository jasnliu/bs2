from bs2.score import match, score, sequence_distance

def test_joint_and_repeats_rests():
 r=[dict(t=t,p=p,dur=.12) for t,p in [(0,60),(.25,60),(.5,72),(.75,64),(1,None)]]
 e=[dict(t=t,ready=t+.04,p=p) for t,p in [(0,60),(.26,60),(.5,60),(1,70),(1.6,39),(2,50)]]
 s=score(r,e,[(0,1.9)])
 assert (s['joint'],s['verified'],s['matched'],s['pitched_matches'],s['extras'],s['misses'],s['octaves'],s['rest_extras'])==(2,4,4,3,1,1,1,1)
 assert s['repeat_correct']==1
def test_competition_pitch_blind():
 assert match([.1,.16],[.055,.12])==[(0,0),(1,1)]
 assert match([.1],[.060,.11,.115])==[(0,1)]
 assert match([.1,.2],[.135,.25],quantizer=lambda t:round(t*10))==[(0,0),(1,1)]
 assert match([0],[.05])==[(0,0)] and match([0],[.05001])==[]
def test_sequence_and_intervals():
 assert sequence_distance([60,61,62],[60,66,61,62])==1
 r=[{'t':1,'p':60}]; e=[{'t':.99,'p':60,'ready':1.1}]
 assert score(r,e,[(0,1),(1,2)])['matched']==0

def test_approved_gestures_keep_distinct_swept_extras():
 from bs2.score import approved_readings
 r=[dict(t=.20,p=62,dur=.22)]
 alt=[dict(t=.20,p=60,dur=.10),dict(t=.33,p=62,dur=.09)]
 g=dict(interval=[.17,.48],reviewer='test',reason='two established pitches or a single scoop',alternatives=[alt])
 for times,expected,extra in [([(.20,62)],0,0),([(.20,60),(.33,62)],1,0),([(.20,60),(.26,61),(.33,62)],1,1)]:
  e=[dict(t=t,p=p,ready=t+.04) for t,p in times];notes,log=approved_readings(r,e,[g]);result=score(notes,e,[[0,.5]])
  assert log[0]['reading']==expected and result['extras']==extra and result['joint']==len(notes)
