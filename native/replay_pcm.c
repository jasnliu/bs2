// TEST ONLY. Capture-only private ALSA PCM, no physical device, no playback.
// Frames become available as CLOCK_MONOTONIC advances. Exact input zero is logged
// at start by this simulated ADC, independently of PortAudio/bs2's own timestamps.
#include <alsa/asoundlib.h>
#include <alsa/pcm_external.h>
#include <sys/timerfd.h>
#include <time.h>
#include <stdio.h>
#include <stdint.h>
#include <errno.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
typedef struct {snd_pcm_ioplug_t io; FILE *file; unsigned long long epoch; } Replay;
static unsigned long long ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return 1000000000ull*t.tv_sec+t.tv_nsec;}
static int start(snd_pcm_ioplug_t *io){
 Replay *p=io->private_data;unsigned long long h=1000000000ull*io->period_size/io->rate;
 struct itimerspec timer={.it_interval={h/1000000000,h%1000000000},.it_value={h/1000000000,h%1000000000}};
 p->epoch=ns();if(timerfd_settime(io->poll_fd,0,&timer,0))return -errno;
 const char *s=getenv("BS2_REPLAY_CLOCK");if(s){FILE *f=fopen(s,"a");if(f){fprintf(f,"%llu\n",p->epoch);fclose(f);}}return 0;
}
static int stop(snd_pcm_ioplug_t *io){struct itimerspec z={0};timerfd_settime(io->poll_fd,0,&z,0);return 0;}
static int prepare(snd_pcm_ioplug_t *io){Replay*p=io->private_data;rewind(p->file);p->epoch=0;return 0;}
static snd_pcm_sframes_t pointer(snd_pcm_ioplug_t*io){Replay*p=io->private_data;if(!p->epoch)return 0;
 return (ns()-p->epoch)*io->rate/1000000000ull%io->buffer_size;}
static int revents(snd_pcm_ioplug_t *io,struct pollfd *p,unsigned int count,unsigned short *v){
 if(!count)return -EINVAL;*v=p[0].revents;
 if(*v&POLLIN){uint64_t tick;ssize_t n=read(io->poll_fd,&tick,sizeof(tick));(void)n;}return 0;
}
static snd_pcm_sframes_t transfer(snd_pcm_ioplug_t*io,const snd_pcm_channel_area_t*a,snd_pcm_uframes_t off,snd_pcm_uframes_t n){
 Replay*p=io->private_data;if(a[0].step!=32)return -EINVAL;
 char*dest=(char*)a[0].addr+a[0].first/8+off*4;size_t k=fread(dest,4,n,p->file);if(k<n)memset(dest+4*k,0,(n-k)*4);return n;
}
static int closer(snd_pcm_ioplug_t *io){Replay*p=io->private_data;fclose(p->file);close(io->poll_fd);free(p);return 0;}
static const snd_pcm_ioplug_callback_t cb={.start=start,.stop=stop,.pointer=pointer,.transfer=transfer,.close=closer,.prepare=prepare,.poll_revents=revents};
SND_PCM_PLUGIN_DEFINE_FUNC(bs2replay){
 (void)root;(void)conf;if(stream!=SND_PCM_STREAM_CAPTURE)return -ENODEV;
 const char *file=getenv("BS2_REPLAY_RAW");if(!file)return -ENOENT;
 Replay *p=calloc(1,sizeof(*p));if(!p)return -ENOMEM;p->file=fopen(file,"rb");if(!p->file){free(p);return -ENOENT;}
 p->io.poll_fd=timerfd_create(CLOCK_MONOTONIC,TFD_NONBLOCK|TFD_CLOEXEC);if(p->io.poll_fd<0){fclose(p->file);free(p);return -EIO;}
 p->io.version=SND_PCM_IOPLUG_VERSION;p->io.flags=SND_PCM_IOPLUG_FLAG_MONOTONIC;p->io.name="bs2 timed file input";p->io.poll_events=POLLIN;p->io.callback=&cb;p->io.private_data=p;
 int ret=snd_pcm_ioplug_create(&p->io,name,stream,mode);if(ret<0){closer(&p->io);return ret;}
 unsigned ac=SND_PCM_ACCESS_RW_INTERLEAVED,fmt=SND_PCM_FORMAT_FLOAT_LE;
 if(snd_pcm_ioplug_set_param_list(&p->io,SND_PCM_IOPLUG_HW_ACCESS,1,&ac)<0 ||
    snd_pcm_ioplug_set_param_list(&p->io,SND_PCM_IOPLUG_HW_FORMAT,1,&fmt)<0 ||
    snd_pcm_ioplug_set_param_minmax(&p->io,SND_PCM_IOPLUG_HW_CHANNELS,1,1)<0 ||
    snd_pcm_ioplug_set_param_minmax(&p->io,SND_PCM_IOPLUG_HW_RATE,48000,48000)<0 ||
    snd_pcm_ioplug_set_param_minmax(&p->io,SND_PCM_IOPLUG_HW_PERIOD_BYTES,128,32768)<0 ||
    snd_pcm_ioplug_set_param_minmax(&p->io,SND_PCM_IOPLUG_HW_BUFFER_BYTES,512,131072)<0 ||
    snd_pcm_ioplug_set_param_minmax(&p->io,SND_PCM_IOPLUG_HW_PERIODS,2,16)<0){
      snd_pcm_ioplug_delete(&p->io);return -EINVAL;}
 *pcmp=p->io.pcm;return 0;
}
SND_PCM_PLUGIN_SYMBOL(bs2replay);
