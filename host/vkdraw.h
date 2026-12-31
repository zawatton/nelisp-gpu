/* SPDX-License-Identifier: GPL-3.0-or-later */
/* vkdraw.h -- the graphics half of vkserver (included by vkserver.c only).
 * The protocol is described in the comment at the top of vkserver.c.
 * Every request is read completely before it is examined, so a refused
 * request never leaves the stream out of step. */

#define G_MAXIMG 1024
#define G_MAXSMP 256
#define G_MAXPIPE 1024
#define G_MAXDIM 8192u
#define G_MAXDRAW 65536u
#define G_UBO 16384u
#define G_UNITS 16
#define G_MAXSETS 4096
#define G_MAXPAY (256u<<20)
#define G_BUDGET ((uint64_t)1<<30)
#define G_NONE 0xffffffffu
#define G_WAIT ((uint64_t)10e9)
#define G_PSTATE 34u

typedef struct {
  int used, kind, fmt, cube; uint32_t w, h, levels, layers, samples;
  VkImage img, rimg; VkDeviceMemory mem, rmem; VkImageView view; uint64_t bytes;
} GImg;
typedef struct { int used, linear; VkSampler s; } GSmp;
typedef struct {
  int refs; uint8_t *key; size_t keylen; VkPipeline pipe;
  uint32_t color, depth, samples; uint32_t nbind, stride[16], inst[16];
  uint32_t nattr, abind[16], aoff[16], asize[16];
  uint8_t unit[G_UNITS];          /* 0 unused, 1 sampler2D, 2 samplerCube */
} GPipe;

static GImg gimg[G_MAXIMG];
static GSmp gsmp[G_MAXSMP];
static GPipe gpipe[G_MAXPIPE];
static uint64_t gbytes;
static int g_ready, g_dead, g_wide;
static VkCommandBuffer gcmd; static VkFence gfence;
static VkDescriptorSetLayout gdsl; static VkPipelineLayout gpl;
static VkDescriptorPool gpool;
static VkPhysicalDeviceLimits glim;
static VkFormat gdsfmt;
static uint32_t gdummy[2]; static VkSampler gdsmp;
static VkBuffer gub; static VkDeviceMemory gubmem; static size_t gubcap;

#define G_TRY(x) do{VkResult _r=(x); if(_r!=VK_SUCCESS){ \
  fprintf(stderr,"vkserver: draw: VK %d at %s:%d\n",_r,__FILE__,__LINE__); goto fail; }}while(0)
#define G_NEED(c,why) do{ if(!(c)){ fprintf(stderr,"vkserver: draw: refused: %s\n",why); goto fail; }}while(0)

/* ---- payload cursor ---- */
typedef struct { const uint8_t *p; size_t n, at; int bad; } GCur;
static uint32_t g_u32(GCur *c){
  uint32_t v=0; if(c->bad||c->n-c->at<4){ c->bad=1; return 0; }
  memcpy(&v,c->p+c->at,4); c->at+=4; return v;
}
static float g_f32(GCur *c){ uint32_t u=g_u32(c); float f; memcpy(&f,&u,4);
  if(!(f>=-3.4e38f && f<=3.4e38f)){ c->bad=1; return 0; } return f; }
static const uint8_t *g_blob(GCur *c, size_t n){
  size_t pad=(n+3)&~(size_t)3;
  if(c->bad||pad<n||c->n-c->at<pad){ c->bad=1; return NULL; }
  const uint8_t *r=c->p+c->at; c->at+=pad; return r;
}

/* ---- commands ---- */
static void g_barrier(VkCommandBuffer cb){
  VkMemoryBarrier mb={VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
  mb.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
  vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       0,1,&mb,0,NULL,0,NULL);
}
static int g_begin(void){
  if(g_dead) return 0;
  VkCommandBufferBeginInfo bg={VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bg.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if(vkResetCommandBuffer(gcmd,0)!=VK_SUCCESS||vkBeginCommandBuffer(gcmd,&bg)!=VK_SUCCESS) return 0;
  g_barrier(gcmd); return 1;
}
/* A submission which does not finish in time leaves the device unusable for
 * drawing: nothing it might still be using is touched again. */
static int g_submit(void){
  g_barrier(gcmd);
  if(vkEndCommandBuffer(gcmd)!=VK_SUCCESS||vkResetFences(dev,1,&gfence)!=VK_SUCCESS) return 0;
  VkSubmitInfo si={VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount=1; si.pCommandBuffers=&gcmd;
  if(vkQueueSubmit(queue,1,&si,gfence)!=VK_SUCCESS){ g_dead=1; return 0; }
  VkResult r=vkWaitForFences(dev,1,&gfence,VK_TRUE,G_WAIT);
  if(r!=VK_SUCCESS){ fprintf(stderr,"vkserver: draw: fence %d, drawing disabled\n",r); g_dead=1; return 0; }
  return 1;
}

/* ---- images ---- */
static VkFormat g_cfmt(uint32_t f){ return f==0?VK_FORMAT_R8G8B8A8_UNORM:f==2?VK_FORMAT_R8G8B8A8_SRGB:VK_FORMAT_R32G32B32A32_SFLOAT; }
static VkImageAspectFlags g_aspect(const GImg *g){
  return g->kind==1 ? VK_IMAGE_ASPECT_DEPTH_BIT|VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT; }

static int g_image(VkFormat fmt,uint32_t w,uint32_t h,uint32_t levels,uint32_t layers,uint32_t samples,
                   VkImageUsageFlags use,int cube,VkImage *img,VkDeviceMemory *mem,uint64_t *bytes){
  VkImageCreateInfo ic={VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ic.flags=cube?VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT:0; ic.imageType=VK_IMAGE_TYPE_2D; ic.format=fmt;
  ic.extent=(VkExtent3D){w,h,1}; ic.mipLevels=levels; ic.arrayLayers=layers;
  ic.samples=(VkSampleCountFlagBits)samples; ic.tiling=VK_IMAGE_TILING_OPTIMAL; ic.usage=use;
  VkImageFormatProperties fp;
  G_NEED(vkGetPhysicalDeviceImageFormatProperties(pd,fmt,ic.imageType,ic.tiling,use,ic.flags,&fp)==VK_SUCCESS
         && w<=fp.maxExtent.width && h<=fp.maxExtent.height && levels<=fp.maxMipLevels
         && (fp.sampleCounts&samples), "image format or size not supported");
  G_TRY(vkCreateImage(dev,&ic,NULL,img));
  VkMemoryRequirements r; vkGetImageMemoryRequirements(dev,*img,&r);
  G_NEED(r.size<=G_BUDGET && gbytes+r.size<=G_BUDGET,"graphics memory budget");
  VkMemoryAllocateInfo ai={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize=r.size;
  int ti=mtype_opt(r.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if(ti<0) ti=mtype_opt(r.memoryTypeBits,0);
  G_NEED(ti>=0,"memory type"); ai.memoryTypeIndex=(uint32_t)ti;
  G_TRY(vkAllocateMemory(dev,&ai,NULL,mem));
  G_TRY(vkBindImageMemory(dev,*img,*mem,0));
  gbytes+=r.size; *bytes+=r.size; return 1;
fail:
  if(*img) vkDestroyImage(dev,*img,NULL);
  if(*mem) vkFreeMemory(dev,*mem,NULL);
  *img=VK_NULL_HANDLE; *mem=VK_NULL_HANDLE; return 0;
}

static VkImageView g_view(const GImg *g,VkImage img,VkImageViewType t,uint32_t level,uint32_t nlevel,
                          uint32_t layer,uint32_t nlayer){
  VkImageViewCreateInfo v={VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  v.image=img; v.viewType=t; v.format=g->kind==1?gdsfmt:g_cfmt(g->fmt);
  v.subresourceRange=(VkImageSubresourceRange){g_aspect(g),level,nlevel,layer,nlayer};
  VkImageView out=VK_NULL_HANDLE;
  if(vkCreateImageView(dev,&v,NULL,&out)!=VK_SUCCESS) return VK_NULL_HANDLE;
  return out;
}

static void g_image_drop(GImg *g){
  if(g->view) vkDestroyImageView(dev,g->view,NULL);
  if(g->img) vkDestroyImage(dev,g->img,NULL);
  if(g->rimg) vkDestroyImage(dev,g->rimg,NULL);
  if(g->mem) vkFreeMemory(dev,g->mem,NULL);
  if(g->rmem) vkFreeMemory(dev,g->rmem,NULL);
  gbytes-=g->bytes; memset(g,0,sizeof(*g));
}

static void g_init_layout(VkImage img,const GImg *g,uint32_t levels){
  VkImageMemoryBarrier b={VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.newLayout=VK_IMAGE_LAYOUT_GENERAL; b.image=img; b.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
  b.srcQueueFamilyIndex=b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
  b.subresourceRange=(VkImageSubresourceRange){g_aspect(g),0,levels,0,g->layers};
  vkCmdPipelineBarrier(gcmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,NULL,0,NULL,1,&b);
  if(g->kind==1){ VkClearDepthStencilValue d={1.0f,0};
    vkCmdClearDepthStencilImage(gcmd,img,VK_IMAGE_LAYOUT_GENERAL,&d,1,&b.subresourceRange); }
  else { VkClearColorValue c={{0,0,0,0}};
    vkCmdClearColorImage(gcmd,img,VK_IMAGE_LAYOUT_GENERAL,&c,1,&b.subresourceRange); }
}

/* Returns the handle or -1. */
static int g_image_new(uint32_t kind,uint32_t fmt,uint32_t w,uint32_t h,uint32_t levels,
                       uint32_t samples,uint32_t cube){
  int i=0; while(i<G_MAXIMG-2 && gimg[i].used) i++;
  if(i==G_MAXIMG-2||kind>2||fmt>2||(fmt==2&&kind!=2)||!w||!h||w>G_MAXDIM||h>G_MAXDIM||cube>1
     ||(samples!=1&&samples!=4)||!levels||levels>14||(levels>1&&(1u<<(levels-1))>(w>h?w:h))
     ||(cube&&(w!=h||kind==1))||(samples==4&&(levels!=1||cube||kind==2))) return -1;
  GImg *g=&gimg[i]; memset(g,0,sizeof(*g));
  g->kind=kind; g->fmt=fmt; g->w=w; g->h=h; g->levels=levels; g->layers=cube?6:1;
  g->samples=samples; g->cube=cube;
  VkFormat vf=kind==1?gdsfmt:g_cfmt(fmt);
  VkImageUsageFlags use=VK_IMAGE_USAGE_TRANSFER_SRC_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT
    |(kind==1?VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT:VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
  VkImageUsageFlags single=use|(kind==1?0:VK_IMAGE_USAGE_SAMPLED_BIT);
  if(kind==1 && samples==1){ VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(pd,gdsfmt,&fp);
    if(fp.optimalTilingFeatures&VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) single|=VK_IMAGE_USAGE_SAMPLED_BIT; }
  VkSampleCountFlags sampled=kind==1?glim.sampledImageDepthSampleCounts&glim.sampledImageStencilSampleCounts
    :glim.sampledImageColorSampleCounts;
  if(samples==4 && (sampled&VK_SAMPLE_COUNT_4_BIT)) use|=VK_IMAGE_USAGE_SAMPLED_BIT;
  if(!g_image(vf,w,h,levels,g->layers,samples,samples==1?single:use,cube,&g->img,&g->mem,&g->bytes)) goto fail;
  if(samples==4 && kind!=1 && !g_image(vf,w,h,1,1,1,single,0,&g->rimg,&g->rmem,&g->bytes)) goto fail;
  if(kind!=1){ g->view=g_view(g,g->rimg?g->rimg:g->img,cube?VK_IMAGE_VIEW_TYPE_CUBE:VK_IMAGE_VIEW_TYPE_2D,
                              0,levels,0,g->layers); G_NEED(g->view,"image view"); }
  else if(single&VK_IMAGE_USAGE_SAMPLED_BIT){ /* sampled depth: the view has no stencil */
    VkImageViewCreateInfo v={VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    v.image=g->img; v.viewType=VK_IMAGE_VIEW_TYPE_2D; v.format=gdsfmt;
    v.subresourceRange=(VkImageSubresourceRange){VK_IMAGE_ASPECT_DEPTH_BIT,0,levels,0,1};
    G_TRY(vkCreateImageView(dev,&v,NULL,&g->view)); }
  G_NEED(g_begin(),"begin");
  g_init_layout(g->img,g,levels); if(g->rimg) g_init_layout(g->rimg,g,1);
  G_NEED(g_submit(),"submit");
  g->used=1; return i;
fail:
  g_image_drop(g); return -1;
}

static GImg *g_get_img(uint32_t h){ return h<G_MAXIMG-2 && gimg[h].used ? &gimg[h] : NULL; }
static int g_rect_ok(const GImg *g,uint32_t level,uint32_t face,uint32_t x,uint32_t y,uint32_t w,uint32_t h){
  if(level>=g->levels||face>=g->layers) return 0;
  uint32_t lw=g->w>>level?g->w>>level:1, lh=g->h>>level?g->h>>level:1;
  return w && h && x<=lw && w<=lw-x && y<=lh && h<=lh-y;
}

/* Upload buffer and uniform ring share one host visible buffer. */
static void *g_stage(size_t n){
  if(n>gubcap){
    if(gub){ vkDestroyBuffer(dev,gub,NULL); vkFreeMemory(dev,gubmem,NULL); gbytes-=gubcap; }
    gub=VK_NULL_HANDLE; gubmem=VK_NULL_HANDLE; gubcap=0;
    size_t cap=65536; while(cap<n) cap*=2;
    G_NEED(gbytes+cap<=G_BUDGET,"graphics memory budget");
    VkBufferCreateInfo bi={VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size=cap;
    bi.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    G_TRY(vkCreateBuffer(dev,&bi,NULL,&gub));
    VkMemoryRequirements r; vkGetBufferMemoryRequirements(dev,gub,&r);
    int ti=mtype_opt(r.memoryTypeBits,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    G_NEED(ti>=0,"host memory");
    VkMemoryAllocateInfo ai={VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize=r.size; ai.memoryTypeIndex=ti;
    G_TRY(vkAllocateMemory(dev,&ai,NULL,&gubmem));
    G_TRY(vkBindBufferMemory(dev,gub,gubmem,0));
    gubcap=cap; gbytes+=cap;
  }
  void *p; G_TRY(vkMapMemory(dev,gubmem,0,VK_WHOLE_SIZE,0,&p)); return p;
fail:
  if(gub && !gubcap){ vkDestroyBuffer(dev,gub,NULL); if(gubmem) vkFreeMemory(dev,gubmem,NULL);
    gub=VK_NULL_HANDLE; gubmem=VK_NULL_HANDLE; }
  return NULL;
}

/* handle level face x y w h nbytes pixels */
static int g_image_write(GCur *c){
  uint32_t ih=g_u32(c),level=g_u32(c),face=g_u32(c),x=g_u32(c),y=g_u32(c),w=g_u32(c),h=g_u32(c),n=g_u32(c);
  const uint8_t *px=g_blob(c,n); GImg *g=g_get_img(ih);
  /* A depth+stencil image takes face 0 (depth, one 24 bit word per pixel) or
   * face 1 (stencil, one byte per pixel). */
  int ds=g && g->kind==1;
  G_NEED(!c->bad && c->at==c->n && g && g->samples==1 && g_rect_ok(g,level,ds?0:face,x,y,w,h)
         && (!ds || (face<=1 && gdsfmt==VK_FORMAT_D24_UNORM_S8_UINT)),"image write");
  G_NEED((uint64_t)w*h*(ds?(face?1:4):g->fmt==1?16:4)==n,"image write size");
  void *p=g_stage(n); G_NEED(p,"staging"); memcpy(p,px,n); vkUnmapMemory(dev,gubmem);
  G_NEED(g_begin(),"begin");
  VkBufferImageCopy r={0}; r.imageSubresource=(VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT,level,face,1};
  if(ds) r.imageSubresource=(VkImageSubresourceLayers){face?VK_IMAGE_ASPECT_STENCIL_BIT:VK_IMAGE_ASPECT_DEPTH_BIT,0,0,1};
  r.imageOffset=(VkOffset3D){(int)x,(int)y,0}; r.imageExtent=(VkExtent3D){w,h,1};
  vkCmdCopyBufferToImage(gcmd,gub,g->img,VK_IMAGE_LAYOUT_GENERAL,1,&r);
  return g_submit();
fail: return 0;
}

/* handle level face x y w h resident word_offset argb */
static int g_image_copy(GCur *c){
  VkImage tmp=VK_NULL_HANDLE; VkDeviceMemory tmem=VK_NULL_HANDLE; uint64_t tb=0; int ok=0;
  uint32_t ih=g_u32(c),level=g_u32(c),face=g_u32(c),x=g_u32(c),y=g_u32(c),w=g_u32(c),h=g_u32(c),
    dst=g_u32(c),off=g_u32(c),argb=g_u32(c);
  GImg *g=g_get_img(ih);
  /* argb 2 copies the depth (24 bit words) and 3 the stencil (bytes) of a
   * one-sample depth+stencil image. */
  int ds=argb>=2;
  G_NEED(!c->bad && c->at==c->n && g && argb<=3 && (g->kind==1)==ds && g_rect_ok(g,level,face,x,y,w,h)
         && (!ds || (g->samples==1 && gdsfmt==VK_FORMAT_D24_UNORM_S8_UINT)),"image copy");
  uint64_t words=argb==3?((uint64_t)w*h+3)/4:(uint64_t)w*h*(g->fmt==1&&!argb?4:1);
  G_NEED(dst<(uint32_t)nres && res[dst].used && (uint64_t)off+words<=res[dst].size,"copy destination");
  VkImage src=g->rimg?g->rimg:g->img;
  if(argb==1) G_NEED(g_image(VK_FORMAT_B8G8R8A8_UNORM,w,h,1,1,1,
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT|VK_IMAGE_USAGE_TRANSFER_DST_BIT,0,&tmp,&tmem,&tb),"temporary");
  G_NEED(g_begin(),"begin");
  VkBufferImageCopy r={0}; r.bufferOffset=(VkDeviceSize)off*4;
  r.imageSubresource=(VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT,level,face,1};
  r.imageOffset=(VkOffset3D){(int)x,(int)y,0}; r.imageExtent=(VkExtent3D){w,h,1};
  if(ds) r.imageSubresource.aspectMask=argb==2?VK_IMAGE_ASPECT_DEPTH_BIT:VK_IMAGE_ASPECT_STENCIL_BIT;
  if(argb==1){
    GImg t={0}; t.layers=1; g_init_layout(tmp,&t,1); g_barrier(gcmd);
    VkImageBlit b={0}; b.srcSubresource=r.imageSubresource;
    b.dstSubresource=(VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
    b.srcOffsets[0]=(VkOffset3D){(int)x,(int)y,0}; b.srcOffsets[1]=(VkOffset3D){(int)(x+w),(int)(y+h),1};
    b.dstOffsets[1]=(VkOffset3D){(int)w,(int)h,1};
    vkCmdBlitImage(gcmd,src,VK_IMAGE_LAYOUT_GENERAL,tmp,VK_IMAGE_LAYOUT_GENERAL,1,&b,VK_FILTER_NEAREST);
    g_barrier(gcmd);
    r.imageSubresource=b.dstSubresource; r.imageOffset=(VkOffset3D){0,0,0}; src=tmp;
  }
  vkCmdCopyImageToBuffer(gcmd,src,VK_IMAGE_LAYOUT_GENERAL,res[dst].buf,1,&r);
  ok=g_submit();
fail:
  if(!g_dead){ if(tmp) vkDestroyImage(dev,tmp,NULL); if(tmem) vkFreeMemory(dev,tmem,NULL); gbytes-=tb; }
  return ok;
}

/* copy the resolved picture of a 4-sample colour image into a plain one */
static int g_resolve_copy(GCur *c){
  GImg *s=g_get_img(g_u32(c)), *d=g_get_img(g_u32(c));
  uint32_t level=g_u32(c),face=g_u32(c),x=g_u32(c),y=g_u32(c),w=g_u32(c),h=g_u32(c);
  G_NEED(!c->bad && c->at==c->n && s && d && s->kind!=1 && s->samples==4 && s->rimg
         && d->kind!=1 && d->samples==1 && d->fmt==s->fmt
         && g_rect_ok(d,level,face,x,y,w,h) && w && h && (uint64_t)x+w<=s->w && (uint64_t)y+h<=s->h,"resolve");
  G_NEED(g_begin(),"begin");
  VkImageCopy r={0};
  r.srcSubresource=(VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
  r.dstSubresource=(VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT,level,face,1};
  r.srcOffset=(VkOffset3D){(int)x,(int)y,0}; r.dstOffset=r.srcOffset; r.extent=(VkExtent3D){w,h,1};
  vkCmdCopyImage(gcmd,s->rimg,VK_IMAGE_LAYOUT_GENERAL,d->img,VK_IMAGE_LAYOUT_GENERAL,1,&r);
  G_NEED(g_submit(),"submit");
  return 1;
fail:
  return 0;
}

static int g_mipmap(GCur *c){
  GImg *g=g_get_img(g_u32(c));
  G_NEED(!c->bad && c->at==c->n && g && g->kind!=1 && g->samples==1,"mipmap");
  VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(pd,g_cfmt(g->fmt),&fp);
  VkFilter f=fp.optimalTilingFeatures&VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT?VK_FILTER_LINEAR:VK_FILTER_NEAREST;
  G_NEED(g_begin(),"begin");
  for(uint32_t l=1;l<g->levels;l++){
    VkImageBlit b={0};
    b.srcSubresource=(VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT,l-1,0,g->layers};
    b.dstSubresource=(VkImageSubresourceLayers){VK_IMAGE_ASPECT_COLOR_BIT,l,0,g->layers};
    b.srcOffsets[1]=(VkOffset3D){(int)(g->w>>(l-1)?g->w>>(l-1):1),(int)(g->h>>(l-1)?g->h>>(l-1):1),1};
    b.dstOffsets[1]=(VkOffset3D){(int)(g->w>>l?g->w>>l:1),(int)(g->h>>l?g->h>>l:1),1};
    vkCmdBlitImage(gcmd,g->img,VK_IMAGE_LAYOUT_GENERAL,g->img,VK_IMAGE_LAYOUT_GENERAL,1,&b,f);
    g_barrier(gcmd);
  }
  return g_submit();
fail: return 0;
}

/* min mag mip(0 none,1 nearest,2 linear) wrapS wrapT wrapR(0 repeat,1 clamp,2 mirror) */
static int g_sampler_new(GCur *c){
  /* an optional seventh word: 0, or 1 + VkCompareOp of a depth comparison */
  uint32_t v[7]={0}; for(int k=0;k<6;k++) v[k]=g_u32(c);
  if(c->at<c->n) v[6]=g_u32(c);
  int i=0; while(i<G_MAXSMP && gsmp[i].used) i++;
  if(c->bad||c->at!=c->n||i==G_MAXSMP||v[0]>1||v[1]>1||v[2]>2||v[3]>2||v[4]>2||v[5]>2||v[6]>8) return -1;
  static const VkSamplerAddressMode am[3]={VK_SAMPLER_ADDRESS_MODE_REPEAT,
    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT};
  VkSamplerCreateInfo s={VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  s.minFilter=(VkFilter)v[0]; s.magFilter=(VkFilter)v[1];
  s.mipmapMode=v[2]==2?VK_SAMPLER_MIPMAP_MODE_LINEAR:VK_SAMPLER_MIPMAP_MODE_NEAREST;
  s.maxLod=v[2]?14.0f:0.25f; s.addressModeU=am[v[3]]; s.addressModeV=am[v[4]]; s.addressModeW=am[v[5]];
  if(v[6]){ s.compareEnable=VK_TRUE; s.compareOp=(VkCompareOp)(v[6]-1); }
  if(vkCreateSampler(dev,&s,NULL,&gsmp[i].s)!=VK_SUCCESS) return -1;
  gsmp[i].used=1; gsmp[i].linear=v[0]||v[1]||v[2]==2; return i;
}

/* ---- shaders and pipelines ---- */

/* Structural check of a module and of its interface.  MODEL is 0 for a vertex
 * and 4 for a fragment module.  Records the sampler types and, for a vertex
 * module, the input locations.  It is not a full SPIR-V validator. */
static int g_spirv(const uint32_t *w,size_t n,uint32_t model,uint8_t *unit,uint32_t *inputs){
  struct id { uint32_t op,a,b,set,binding,loc; uint8_t hasset,hasbind,hasloc; } *t=NULL; int ok=0,entry=0,infn=0,inblock=0;
  G_NEED(n>=5 && w[0]==0x07230203u && w[3]>0 && w[3]<=65536,"not SPIR-V");
  uint32_t bound=w[3];
  t=calloc(bound,sizeof(*t)); G_NEED(t,"memory");
  for(size_t i=5;i<n;){
    uint32_t len=w[i]>>16,op=w[i]&0xffffu; G_NEED(len && len<=n-i,"SPIR-V instruction length");
    const uint32_t *a=w+i+1;
#define ID(x) G_NEED((x)<bound,"SPIR-V id")
    /* A driver may loop or crash on unfinished functions and blocks. */
    if(op==54){ G_NEED(!infn,"SPIR-V function nesting"); infn=1; }
    else if(op==56){ G_NEED(infn && !inblock,"SPIR-V function end"); infn=0; }
    else if(op==248){ G_NEED(infn && !inblock,"SPIR-V label"); inblock=1; }
    else if(op>=249 && op<=255){ G_NEED(inblock,"SPIR-V terminator"); inblock=0; }
    if(op==17){ G_NEED(len==2 && (a[0]==1||a[0]==50||a[0]==51),"SPIR-V capability"); }
    else if(op==15){ G_NEED(len>=4 && a[0]==model && !entry && !strncmp((const char*)(a+2),"main",8),
                            "SPIR-V entry point"); entry=1; }
    else if(op==71 && len>=3){ ID(a[0]);
      G_NEED(a[1]!=3,"storage buffers not allowed");
      if(len>=4){ if(a[1]==33){ t[a[0]].binding=a[2]; t[a[0]].hasbind=1; }
                  if(a[1]==34){ t[a[0]].set=a[2]; t[a[0]].hasset=1; }
                  if(a[1]==30){ t[a[0]].loc=a[2]; t[a[0]].hasloc=1; } } }
    else if(op==25){ G_NEED(len>=9,"SPIR-V image"); ID(a[0]); t[a[0]].op=25; t[a[0]].a=a[2];
      t[a[0]].b=a[4]|a[5]|(a[6]!=1); }
    else if(op==27){ G_NEED(len==3,"SPIR-V type"); ID(a[0]); ID(a[1]); t[a[0]].op=27; t[a[0]].a=a[1]; }
    else if(op==32){ G_NEED(len==4,"SPIR-V type"); ID(a[0]); ID(a[2]); t[a[0]].op=32; t[a[0]].a=a[2]; }
    else if(op==59){ G_NEED(len>=4,"SPIR-V variable"); ID(a[0]); ID(a[1]);
      uint32_t sc=a[2],v=a[1];
      G_NEED(sc==0||sc==1||sc==2||sc==3||sc==6||sc==7||sc==9,"SPIR-V storage class");
      if(sc==0||sc==2) G_NEED(t[v].hasbind && t[v].hasset && t[v].set==0 && t[a[0]].op==32,"descriptor decoration");
      if(sc==2) G_NEED(t[v].binding==0,"uniform block must be binding 0");
      if(sc==0){ uint32_t si=t[a[0]].a; G_NEED(t[si].op==27 && t[t[si].a].op==25,"only sampled images");
        uint32_t im=t[si].a,dim=t[im].a,b=t[v].binding;
        G_NEED(b>=1 && b<=G_UNITS && (dim==1||dim==3) && !t[im].b,"sampler binding or type");
        uint8_t k=dim==1?1:2; G_NEED(!unit[b-1]||unit[b-1]==k,"sampler type differs between stages");
        unit[b-1]=k; }
      if(sc==1 && model==0 && t[v].hasloc){ G_NEED(t[v].loc<16,"attribute location"); *inputs|=1u<<t[v].loc; }
    }
#undef ID
    i+=len;
  }
  G_NEED(entry && !infn,"no entry point or unfinished function");
  ok=1;
fail: free(t); return ok;
}

static VkRenderPass g_pass(uint32_t color,int depth,uint32_t samples){
  static VkRenderPass cache[8]; int k=(int)color*4+depth*2+(samples==4);
  if(cache[k]) return cache[k];
  VkAttachmentDescription a[3]; VkAttachmentReference cr,dr,rr; uint32_t n=0;
  VkSubpassDescription sp={0}; sp.pipelineBindPoint=VK_PIPELINE_BIND_POINT_GRAPHICS;
  memset(a,0,sizeof(a));
  a[0].format=g_cfmt(color); a[0].samples=(VkSampleCountFlagBits)samples;
  a[0].loadOp=VK_ATTACHMENT_LOAD_OP_LOAD; a[0].storeOp=VK_ATTACHMENT_STORE_OP_STORE;
  a[0].stencilLoadOp=VK_ATTACHMENT_LOAD_OP_LOAD; a[0].stencilStoreOp=VK_ATTACHMENT_STORE_OP_STORE;
  a[0].initialLayout=a[0].finalLayout=VK_IMAGE_LAYOUT_GENERAL;
  cr=(VkAttachmentReference){n++,VK_IMAGE_LAYOUT_GENERAL}; sp.colorAttachmentCount=1; sp.pColorAttachments=&cr;
  if(depth){ a[n]=a[0]; a[n].format=gdsfmt; dr=(VkAttachmentReference){n++,VK_IMAGE_LAYOUT_GENERAL};
    sp.pDepthStencilAttachment=&dr; }
  if(samples==4){ a[n]=a[0]; a[n].samples=VK_SAMPLE_COUNT_1_BIT; a[n].loadOp=VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    rr=(VkAttachmentReference){n++,VK_IMAGE_LAYOUT_GENERAL}; sp.pResolveAttachments=&rr; }
  VkRenderPassCreateInfo rp={VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
  rp.attachmentCount=n; rp.pAttachments=a; rp.subpassCount=1; rp.pSubpasses=&sp;
  if(vkCreateRenderPass(dev,&rp,NULL,&cache[k])!=VK_SUCCESS) cache[k]=VK_NULL_HANDLE;
  return cache[k];
}

/* Payload: vs_bytes module fs_bytes module nstate state[nstate].  State words:
 *  0 colorformat 1 has_depth 2 samples 3 topology 4 cull 5 front
 *  6 depth_test 7 depth_write 8 depth_func 9 stencil_test
 *  10..15 front: fail zfail pass func compare_mask write_mask
 *  16..21 back: the same
 *  22 blend 23 srcRGB 24 dstRGB 25 opRGB 26 srcA 27 dstA 28 opA
 *  29 colormask 30 polygon_offset 31 factor(f32) 32 units(f32) 33 nbind,
 * then per binding: stride instance_rate; then nattr; then per attribute:
 * location binding format offset. */
static int g_pipeline_new(GCur *c){
  VkShaderModule mod[2]={0,0}; uint32_t *code[2]={0,0}; const uint8_t *raw[2]; uint32_t len[2];
  int slot=-1,result=-1; uint8_t *key=NULL; GPipe p; memset(&p,0,sizeof(p)); uint32_t inputs=0,have=0;
  for(int i=0;i<G_MAXPIPE;i++){
    if(gpipe[i].refs && gpipe[i].keylen==c->n && !memcmp(gpipe[i].key,c->p,c->n)){ gpipe[i].refs++; return i; }
    if(!gpipe[i].refs && slot<0) slot=i;
  }
  G_NEED(slot>=0,"pipeline table full");
  for(int s=0;s<2;s++){ len[s]=g_u32(c); raw[s]=g_blob(c,len[s]);
    G_NEED(!c->bad && len[s]%4==0 && len[s]<=(1u<<20),"shader size");
    code[s]=malloc(len[s]?len[s]:4); G_NEED(code[s],"memory"); memcpy(code[s],raw[s],len[s]); }
  uint32_t ns=g_u32(c); G_NEED(ns>=G_PSTATE+1,"state length");
  uint32_t v[G_PSTATE]; for(uint32_t k=0;k<G_PSTATE;k++) v[k]=g_u32(c);
  float pofs[2]; memcpy(&pofs[0],&v[31],4); memcpy(&pofs[1],&v[32],4);
  VkVertexInputBindingDescription bd[16]; VkVertexInputAttributeDescription ad[16];
  p.nbind=v[33]; G_NEED(p.nbind<=16,"bindings");
  for(uint32_t b=0;b<p.nbind;b++){ p.stride[b]=g_u32(c); p.inst[b]=g_u32(c);
    G_NEED(p.stride[b]<=2048 && p.stride[b]%4==0 && p.inst[b]<=1,"stride or rate");
    bd[b]=(VkVertexInputBindingDescription){b,p.stride[b],
      p.inst[b]?VK_VERTEX_INPUT_RATE_INSTANCE:VK_VERTEX_INPUT_RATE_VERTEX}; }
  p.nattr=g_u32(c); G_NEED(p.nattr<=16,"attributes");
  static const struct { VkFormat f; uint32_t size; } vf[]={
    {VK_FORMAT_R32_SFLOAT,4},{VK_FORMAT_R32G32_SFLOAT,8},{VK_FORMAT_R32G32B32_SFLOAT,12},
    {VK_FORMAT_R32G32B32A32_SFLOAT,16},{VK_FORMAT_R8G8B8A8_UNORM,4},{VK_FORMAT_R8G8B8A8_SNORM,4},
    {VK_FORMAT_R8G8B8A8_USCALED,4},{VK_FORMAT_R8G8B8A8_SSCALED,4},{VK_FORMAT_R16G16_UNORM,4},
    {VK_FORMAT_R16G16_SNORM,4},{VK_FORMAT_R16G16_USCALED,4},{VK_FORMAT_R16G16_SSCALED,4},
    {VK_FORMAT_R16G16B16A16_UNORM,8},{VK_FORMAT_R16G16B16A16_SNORM,8},
    {VK_FORMAT_R16G16B16A16_USCALED,8},{VK_FORMAT_R16G16B16A16_SSCALED,8}};
  for(uint32_t a=0;a<p.nattr;a++){
    uint32_t loc=g_u32(c),b=g_u32(c),f=g_u32(c),off=g_u32(c);
    G_NEED(loc<16 && !(have>>loc&1) && b<p.nbind && f<16 && off<=2047 && off%4==0,"attribute");
    VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(pd,vf[f].f,&fp);
    G_NEED(fp.bufferFeatures&VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT,"vertex format not supported");
    have|=1u<<loc; p.abind[a]=b; p.aoff[a]=off; p.asize[a]=vf[f].size;
    ad[a]=(VkVertexInputAttributeDescription){loc,b,vf[f].f,off};
  }
  G_NEED(!c->bad && c->at==c->n,"state length");
  G_NEED(v[0]<=1 && v[1]<=1 && (v[2]==1||v[2]==4) && v[3]<=5 && v[4]<=3 && v[5]<=1
         && v[6]<=1 && v[7]<=1 && v[8]<=7 && v[9]<=1 && v[22]<=1 && v[29]<=15 && v[30]<=1,"state value");
  for(int k=10;k<22;k+=6) G_NEED(v[k]<=7&&v[k+1]<=7&&v[k+2]<=7&&v[k+3]<=7&&v[k+4]<=255&&v[k+5]<=255,"stencil");
  /* factors 0..14 are VkBlendFactor 0..14; operations 0..4 VkBlendOp */
  G_NEED(v[23]<=14&&v[24]<=14&&v[25]<=4&&v[26]<=14&&v[27]<=14&&v[28]<=4,"blend");
  G_NEED(pofs[0]>=-1e9f&&pofs[0]<=1e9f&&pofs[1]>=-1e9f&&pofs[1]<=1e9f,"polygon offset");
  p.color=v[0]; p.depth=v[1]; p.samples=v[2];
  if(v[22]){ VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(pd,g_cfmt(v[0]),&fp);
    G_NEED(fp.optimalTilingFeatures&VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT,"no blending for format"); }
  for(int s=0;s<2;s++){
    G_NEED(g_spirv(code[s],len[s]/4,s?4:0,p.unit,&inputs),"shader");
    VkShaderModuleCreateInfo sm={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; sm.codeSize=len[s]; sm.pCode=code[s];
    G_TRY(vkCreateShaderModule(dev,&sm,NULL,&mod[s]));
  }
  G_NEED((inputs&~have)==0,"vertex input without attribute");
  VkRenderPass rp=g_pass(p.color,p.depth,p.samples); G_NEED(rp,"render pass");
  VkPipelineShaderStageCreateInfo st[2]={{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO},
                                        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
  st[0].stage=VK_SHADER_STAGE_VERTEX_BIT; st[1].stage=VK_SHADER_STAGE_FRAGMENT_BIT;
  st[0].module=mod[0]; st[1].module=mod[1]; st[0].pName=st[1].pName="main";
  VkPipelineVertexInputStateCreateInfo vi={VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  vi.vertexBindingDescriptionCount=p.nbind; vi.pVertexBindingDescriptions=bd;
  vi.vertexAttributeDescriptionCount=p.nattr; vi.pVertexAttributeDescriptions=ad;
  VkPipelineInputAssemblyStateCreateInfo ia={VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  ia.topology=(VkPrimitiveTopology)v[3];
  VkPipelineViewportStateCreateInfo vp={VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  vp.viewportCount=vp.scissorCount=1;
  VkPipelineRasterizationStateCreateInfo rs={VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  rs.polygonMode=VK_POLYGON_MODE_FILL; rs.cullMode=(VkCullModeFlags)v[4]; rs.frontFace=(VkFrontFace)v[5];
  rs.depthBiasEnable=v[30]; rs.depthBiasSlopeFactor=pofs[0]; rs.depthBiasConstantFactor=pofs[1]; rs.lineWidth=1;
  VkPipelineMultisampleStateCreateInfo ms={VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  ms.rasterizationSamples=(VkSampleCountFlagBits)p.samples;
  VkPipelineDepthStencilStateCreateInfo ds={VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  ds.depthTestEnable=v[6]; ds.depthWriteEnable=v[7]; ds.depthCompareOp=(VkCompareOp)v[8]; ds.stencilTestEnable=v[9];
  VkStencilOpState *face[2]={&ds.front,&ds.back};
  for(int k=0;k<2;k++){ const uint32_t *s=v+10+6*k;
    *face[k]=(VkStencilOpState){(VkStencilOp)s[0],(VkStencilOp)s[2],(VkStencilOp)s[1],(VkCompareOp)s[3],s[4],s[5],0}; }
  VkPipelineColorBlendAttachmentState ba={v[22],(VkBlendFactor)v[23],(VkBlendFactor)v[24],(VkBlendOp)v[25],
    (VkBlendFactor)v[26],(VkBlendFactor)v[27],(VkBlendOp)v[28],v[29]};
  VkPipelineColorBlendStateCreateInfo cb={VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  cb.attachmentCount=1; cb.pAttachments=&ba;
  VkDynamicState dyn[]={VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR,VK_DYNAMIC_STATE_BLEND_CONSTANTS,
    VK_DYNAMIC_STATE_STENCIL_REFERENCE,VK_DYNAMIC_STATE_LINE_WIDTH};
  VkPipelineDynamicStateCreateInfo dy={VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dy.dynamicStateCount=5; dy.pDynamicStates=dyn;
  VkGraphicsPipelineCreateInfo gp={VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  gp.stageCount=2; gp.pStages=st; gp.pVertexInputState=&vi; gp.pInputAssemblyState=&ia; gp.pViewportState=&vp;
  gp.pRasterizationState=&rs; gp.pMultisampleState=&ms; gp.pDepthStencilState=&ds; gp.pColorBlendState=&cb;
  gp.pDynamicState=&dy; gp.layout=gpl; gp.renderPass=rp;
  key=malloc(c->n); G_NEED(key,"memory"); memcpy(key,c->p,c->n);
  G_TRY(vkCreateGraphicsPipelines(dev,VK_NULL_HANDLE,1,&gp,NULL,&p.pipe));
  p.refs=1; p.key=key; p.keylen=c->n; key=NULL; gpipe[slot]=p; result=slot;
fail:
  free(key);
  for(int s=0;s<2;s++){ if(mod[s]) vkDestroyShaderModule(dev,mod[s],NULL); free(code[s]); }
  return result;
}

/* ---- the batch ---- */
typedef struct {
  GPipe *p; int32_t vx,vy,sx,sy; uint32_t vw,vh,sw,sh,sref[2]; float z0,z1,blend[4],lw,push[4];
  uint32_t nvb; VkBuffer vb[16]; VkDeviceSize vo[16]; uint32_t vres[16];
  uint32_t itype,ires,ioff; const uint8_t *ub; uint32_t ubytes;
  uint32_t tex[G_UNITS],smp[G_UNITS]; uint32_t first,count,inst; uint32_t imax; uint32_t iat;
} GDraw;

static int g_parse_draw(GCur *c,GDraw *d,uint32_t color,int depth,uint32_t samples){
  memset(d,0,sizeof(*d));
  uint32_t ph=g_u32(c);
  d->vx=(int32_t)g_u32(c); d->vy=(int32_t)g_u32(c); d->vw=g_u32(c); d->vh=g_u32(c);
  d->z0=g_f32(c); d->z1=g_f32(c);
  d->sx=(int32_t)g_u32(c); d->sy=(int32_t)g_u32(c); d->sw=g_u32(c); d->sh=g_u32(c);
  for(int k=0;k<4;k++) d->blend[k]=g_f32(c);
  d->sref[0]=g_u32(c); d->sref[1]=g_u32(c); d->lw=g_f32(c);
  for(int k=0;k<4;k++){ uint32_t u=g_u32(c); memcpy(&d->push[k],&u,4); }
  G_NEED(!c->bad && ph<G_MAXPIPE && gpipe[ph].refs,"pipeline handle");
  GPipe *p=d->p=&gpipe[ph];
  G_NEED(p->color==color && (int)p->depth==depth && p->samples==samples,"pipeline does not fit the target");
  G_NEED(d->vw>0 && d->vw<=glim.maxViewportDimensions[0] && d->vh>0 && d->vh<=glim.maxViewportDimensions[1]
         && d->vx>=-32768 && d->vx<=32767 && d->vy>=-32768 && d->vy<=32767
         && (float)(d->vx+(int64_t)d->vw)<=glim.viewportBoundsRange[1]
         && (float)(d->vy+(int64_t)d->vh)<=glim.viewportBoundsRange[1]
         && d->z0>=0 && d->z0<=1 && d->z1>=0 && d->z1<=1,"viewport");
  G_NEED(d->sx>=0 && d->sy>=0 && d->sx<=32767 && d->sy<=32767 && d->sw<=32767 && d->sh<=32767,"scissor");
  G_NEED(d->sref[0]<=255 && d->sref[1]<=255,"stencil reference");
  G_NEED(d->lw==1.0f || (g_wide && d->lw>=glim.lineWidthRange[0] && d->lw<=glim.lineWidthRange[1]),"line width");
  d->nvb=g_u32(c); G_NEED(d->nvb==p->nbind,"vertex buffer count");
  for(uint32_t b=0;b<d->nvb;b++){ uint32_t h=g_u32(c),off=g_u32(c);
    G_NEED(!c->bad && h<(uint32_t)nres && res[h].used && off%4==0 && off<=(uint64_t)res[h].size*4,"vertex buffer");
    d->vres[b]=h; d->vb[b]=res[h].buf; d->vo[b]=off; }
  d->itype=g_u32(c); G_NEED(d->itype<=2,"index type");
  if(d->itype){ d->ires=g_u32(c); d->ioff=g_u32(c);
    G_NEED(!c->bad && d->ires<(uint32_t)nres && res[d->ires].used && d->ioff%(d->itype*2)==0,"index buffer"); }
  d->ubytes=g_u32(c); G_NEED(d->ubytes<=G_UBO,"uniform size"); d->ub=g_blob(c,d->ubytes);
  uint32_t nt=g_u32(c); G_NEED(nt<=G_UNITS,"texture count");
  for(int k=0;k<G_UNITS;k++) d->tex[k]=d->smp[k]=G_NONE;
  for(uint32_t i=0;i<nt;i++){ uint32_t u=g_u32(c),t=g_u32(c),s=g_u32(c);
    G_NEED(!c->bad && u<G_UNITS && d->tex[u]==G_NONE && g_get_img(t) && s<G_MAXSMP && gsmp[s].used,"texture");
    GImg *g=&gimg[t]; G_NEED(g->kind!=1||g->view,"depth texture");
    G_NEED(!p->unit[u] || (p->unit[u]==2)==g->cube,"texture type differs from shader");
    if(g->fmt==1 && gsmp[s].linear){ VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(pd,g_cfmt(1),&fp);
      G_NEED(fp.optimalTilingFeatures&VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,"no linear float"); }
    d->tex[u]=t; d->smp[u]=s; }
  d->first=g_u32(c); d->count=g_u32(c); d->inst=g_u32(c);
  G_NEED(!c->bad && d->count<=(1u<<28) && d->inst<=(1u<<24) && d->first<=(1u<<28),"draw range");
  if(d->itype) G_NEED((uint64_t)d->ioff+((uint64_t)d->first+d->count)*d->itype*2<=(uint64_t)res[d->ires].size*4,
                      "index range");
  return 1;
fail: return 0;
}

/* Largest index of every indexed draw, read back in one submission. */
static int g_max_index(GDraw *d,uint32_t nd){
  uint64_t words=0;
  for(uint32_t i=0;i<nd;i++){
    if(!d[i].itype || !d[i].count) continue;
    GDraw *q=&d[i];
    if(i && d[i-1].itype==q->itype && d[i-1].ires==q->ires && d[i-1].ioff==q->ioff
       && d[i-1].first==q->first && d[i-1].count==q->count){ q->iat=G_NONE; continue; }
    q->iat=(uint32_t)words; words+=((uint64_t)q->count*q->itype*2+(q->ioff+q->first*q->itype*2)%4+3)/4;
    G_NEED(words<=(1u<<24),"too much index data");
  }
  if(!words) return 1;
  readback_reserve((uint32_t)words);
  G_NEED(g_begin(),"begin");
  for(uint32_t i=0;i<nd;i++){ GDraw *q=&d[i]; if(!q->itype||!q->count||q->iat==G_NONE) continue;
    uint64_t a=q->ioff+(uint64_t)q->first*q->itype*2, b=a+(uint64_t)q->count*q->itype*2;
    VkBufferCopy bc={a&~(uint64_t)3,(VkDeviceSize)q->iat*4,((b+3)&~(uint64_t)3)-(a&~(uint64_t)3)};
    vkCmdCopyBuffer(gcmd,res[q->ires].buf,rb_buf,1,&bc); }
  G_NEED(g_submit(),"submit");
  void *m; G_TRY(vkMapMemory(dev,rb_mem,0,words*4,0,&m));
  for(uint32_t i=0;i<nd;i++){ GDraw *q=&d[i]; if(!q->itype||!q->count) continue;
    if(q->iat==G_NONE){ q->imax=d[i-1].imax; continue; }
    const uint8_t *s=(const uint8_t*)m+(size_t)q->iat*4+(q->ioff+q->first*q->itype*2)%4; uint32_t mx=0;
    if(q->itype==1) for(uint32_t k=0;k<q->count;k++){ uint16_t v; memcpy(&v,s+2*k,2); if(v>mx) mx=v; }
    else for(uint32_t k=0;k<q->count;k++){ uint32_t v; memcpy(&v,s+4*k,4); if(v>mx) mx=v; }
    q->imax=mx; }
  vkUnmapMemory(dev,rb_mem);
  return 1;
fail: return 0;
}

static int g_vertex_bounds(const GDraw *d){
  const GPipe *p=d->p; if(!d->count||!d->inst) return 1;
  uint64_t vmax=d->itype?d->imax:(uint64_t)d->first+d->count-1;
  for(uint32_t a=0;a<p->nattr;a++){ uint32_t b=p->abind[a];
    uint64_t last=p->inst[b]?d->inst-1:vmax;
    if(d->vo[b]+last*p->stride[b]+p->aoff[a]+p->asize[a]>(uint64_t)res[d->vres[b]].size*4) return 0; }
  return 1;
}

/* color level face depth clearbits rgba[4] depth stencil rect[4] ndraws draws */
static int g_batch(GCur *c){
  GDraw *d=NULL; VkImageView views[3]={0,0,0}; VkFramebuffer fb=VK_NULL_HANDLE; int ok=0; void *m=NULL;
  uint32_t ch=g_u32(c),level=g_u32(c),face=g_u32(c),dh=g_u32(c),bits=g_u32(c);
  VkClearValue cc; for(int k=0;k<4;k++) cc.color.float32[k]=g_f32(c);
  float cd=g_f32(c); uint32_t cs=g_u32(c);
  uint32_t rx=g_u32(c),ry=g_u32(c),rw=g_u32(c),rh=g_u32(c),nd=g_u32(c);
  GImg *ci=g_get_img(ch), *di=dh==G_NONE?NULL:g_get_img(dh);
  G_NEED(!c->bad && ci && ci->kind!=1 && level<ci->levels && face<ci->layers,"colour target");
  uint32_t w=ci->w>>level?ci->w>>level:1, h=ci->h>>level?ci->h>>level:1;
  G_NEED(dh==G_NONE || (di && di->kind==1 && di->w>=w && di->h>=h && di->samples==ci->samples),"depth target");
  /* Bit 8: the viewport is not flipped, so row 0 of the target is at the
   * bottom of clip space; the pipelines must then exchange the front face. */
  int noflip=(bits&8)!=0; bits&=~8u;
  G_NEED(bits<=7 && (di || !(bits&6)) && cd>=0 && cd<=1 && cs<=255,"clear");
  G_NEED(!bits || (rw && rh && rx<=w && rw<=w-rx && ry<=h && rh<=h-ry),"clear rectangle");
  G_NEED(nd<=G_MAXDRAW,"too many draws");
  d=malloc((nd?nd:1)*sizeof(*d)); G_NEED(d,"memory");
  size_t align=glim.minUniformBufferOffsetAlignment?glim.minUniformBufferOffsetAlignment:1, ubn=0;
  for(uint32_t i=0;i<nd;i++){
    G_NEED(g_parse_draw(c,&d[i],ci->fmt,di!=NULL,ci->samples),"draw");
    for(int u=0;u<G_UNITS;u++) G_NEED(dh==G_NONE || d[i].tex[u]!=dh,"depth target sampled");
    for(int k=0;k<G_UNITS;k++) G_NEED(d[i].tex[k]!=ch,"target bound as texture");
    ubn+=(d[i].ubytes+align-1)/align*align;
  }
  G_NEED(c->at==c->n,"trailing data");
  G_NEED(g_max_index(d,nd),"index data");
  for(uint32_t i=0;i<nd;i++) G_NEED(g_vertex_bounds(&d[i]),"vertex data too short");
  m=g_stage(ubn+G_UBO); G_NEED(m,"uniform memory");
  G_TRY(vkResetDescriptorPool(dev,gpool,0));
  VkRenderPass rp=g_pass(ci->fmt,di!=NULL,ci->samples); G_NEED(rp,"render pass");
  uint32_t nv=0;
  views[nv]=g_view(ci,ci->img,VK_IMAGE_VIEW_TYPE_2D,level,1,face,1); G_NEED(views[nv],"view"); nv++;
  if(di){ views[nv]=g_view(di,di->img,VK_IMAGE_VIEW_TYPE_2D,0,1,0,1); G_NEED(views[nv],"view"); nv++; }
  if(ci->samples==4){ views[nv]=g_view(ci,ci->rimg,VK_IMAGE_VIEW_TYPE_2D,0,1,0,1); G_NEED(views[nv],"view"); nv++; }
  VkFramebufferCreateInfo fi={VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
  fi.renderPass=rp; fi.attachmentCount=nv; fi.pAttachments=views; fi.width=w; fi.height=h; fi.layers=1;
  G_TRY(vkCreateFramebuffer(dev,&fi,NULL,&fb));
  G_NEED(g_begin(),"begin");
  VkRenderPassBeginInfo rb={VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
  rb.renderPass=rp; rb.framebuffer=fb; rb.renderArea.extent=(VkExtent2D){w,h};
  vkCmdBeginRenderPass(gcmd,&rb,VK_SUBPASS_CONTENTS_INLINE);
  if(bits){
    VkClearAttachment ca[2]; uint32_t na=0;
    if(bits&1){ ca[na]=(VkClearAttachment){VK_IMAGE_ASPECT_COLOR_BIT,0,cc}; na++; }
    if(bits&6){ ca[na].aspectMask=(bits&2?VK_IMAGE_ASPECT_DEPTH_BIT:0)|(bits&4?VK_IMAGE_ASPECT_STENCIL_BIT:0);
      ca[na].colorAttachment=0; ca[na].clearValue.depthStencil=(VkClearDepthStencilValue){cd,cs}; na++; }
    VkClearRect cr={{{(int)rx,(int)ry},{rw,rh}},0,1};
    vkCmdClearAttachments(gcmd,na,ca,1,&cr);
  }
  VkDescriptorSet set=VK_NULL_HANDLE; uint32_t sets=0; size_t at=0; const GDraw *prev=NULL;
  for(uint32_t i=0;i<nd;i++){
    GDraw *q=&d[i]; GPipe *p=q->p;
    if(!set || memcmp(prev->tex,q->tex,sizeof(q->tex)) || memcmp(prev->smp,q->smp,sizeof(q->smp))
       || memcmp(prev->p->unit,p->unit,sizeof(p->unit))){
      VkDescriptorSetAllocateInfo da={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      da.descriptorPool=gpool; da.descriptorSetCount=1; da.pSetLayouts=&gdsl;
      if(++sets>G_MAXSETS || vkAllocateDescriptorSets(dev,&da,&set)!=VK_SUCCESS){
        fprintf(stderr,"vkserver: draw: too many texture changes\n"); goto pass_fail; }
      VkDescriptorBufferInfo bi={gub,0,G_UBO}; VkDescriptorImageInfo ii[G_UNITS]; VkWriteDescriptorSet wr[G_UNITS+1];
      memset(wr,0,sizeof(wr));
      for(int k=0;k<=G_UNITS;k++){ wr[k].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[k].dstSet=set;
        wr[k].dstBinding=k; wr[k].descriptorCount=1;
        if(!k){ wr[k].descriptorType=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; wr[k].pBufferInfo=&bi; continue; }
        int u=k-1; uint32_t t=q->tex[u]; int bound=t!=G_NONE && p->unit[u];
        ii[u].sampler=bound?gsmp[q->smp[u]].s:gdsmp;
        ii[u].imageView=gimg[bound?t:gdummy[p->unit[u]==2]].view; ii[u].imageLayout=VK_IMAGE_LAYOUT_GENERAL;
        wr[k].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; wr[k].pImageInfo=&ii[u]; }
      vkUpdateDescriptorSets(dev,G_UNITS+1,wr,0,NULL);
    }
    prev=q;
    uint32_t dyn=(uint32_t)at;
    if(q->ubytes){ memcpy((char*)m+at,q->ub,q->ubytes); at+=(q->ubytes+align-1)/align*align; }
    if(!q->count||!q->inst) continue;
    vkCmdBindPipeline(gcmd,VK_PIPELINE_BIND_POINT_GRAPHICS,p->pipe);
    vkCmdBindDescriptorSets(gcmd,VK_PIPELINE_BIND_POINT_GRAPHICS,gpl,0,1,&set,1,&dyn);
    VkViewport vp={(float)q->vx,(float)q->vy+(float)q->vh,(float)q->vw,-(float)q->vh,q->z0,q->z1};
    if(noflip){ vp.y=(float)q->vy; vp.height=(float)q->vh; }
    VkRect2D sc={{q->sx,q->sy},{q->sw,q->sh}};
    vkCmdSetViewport(gcmd,0,1,&vp); vkCmdSetScissor(gcmd,0,1,&sc);
    vkCmdSetBlendConstants(gcmd,q->blend); vkCmdSetLineWidth(gcmd,q->lw);
    vkCmdSetStencilReference(gcmd,VK_STENCIL_FACE_FRONT_BIT,q->sref[0]);
    vkCmdSetStencilReference(gcmd,VK_STENCIL_FACE_BACK_BIT,q->sref[1]);
    vkCmdPushConstants(gcmd,gpl,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,0,16,q->push);
    if(q->nvb) vkCmdBindVertexBuffers(gcmd,0,q->nvb,q->vb,q->vo);
    if(q->itype){ vkCmdBindIndexBuffer(gcmd,res[q->ires].buf,q->ioff,
                    q->itype==1?VK_INDEX_TYPE_UINT16:VK_INDEX_TYPE_UINT32);
      vkCmdDrawIndexed(gcmd,q->count,q->inst,q->first,0,0); }
    else vkCmdDraw(gcmd,q->count,q->inst,q->first,0);
  }
  vkCmdEndRenderPass(gcmd);
  ok=g_submit();
  goto fail;
pass_fail:
  vkCmdEndRenderPass(gcmd); vkEndCommandBuffer(gcmd);
fail:
  if(m) vkUnmapMemory(dev,gubmem);
  if(!g_dead){ if(fb) vkDestroyFramebuffer(dev,fb,NULL);
    for(int k=0;k<3;k++) if(views[k]) vkDestroyImageView(dev,views[k],NULL); }
  free(d); return ok;
}

/* ---- set-up on the first drawing request ---- */
#include "vkmsaa.h"

static int g_init(void){
  if(g_ready) return g_ready>0;
  g_ready=-1;
  uint32_t nq=8; VkQueueFamilyProperties qf[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd,&nq,qf);
  G_NEED(cq<nq && (qf[cq].queueFlags&VK_QUEUE_GRAPHICS_BIT),"the queue has no graphics");
  VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(pd,&pr); glim=pr.limits;
  VkPhysicalDeviceFeatures f; vkGetPhysicalDeviceFeatures(pd,&f); g_wide=f.wideLines;
  VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(pd,VK_FORMAT_D24_UNORM_S8_UINT,&fp);
  gdsfmt=fp.optimalTilingFeatures&VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
    ?VK_FORMAT_D24_UNORM_S8_UINT:VK_FORMAT_D32_SFLOAT_S8_UINT;
  VkCommandBufferAllocateInfo ba={VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ba.commandPool=cmdpool; ba.commandBufferCount=1; G_TRY(vkAllocateCommandBuffers(dev,&ba,&gcmd));
  VkFenceCreateInfo fi={VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; G_TRY(vkCreateFence(dev,&fi,NULL,&gfence));
  VkDescriptorSetLayoutBinding b[G_UNITS+1]; memset(b,0,sizeof(b));
  for(int k=0;k<=G_UNITS;k++){ b[k].binding=k; b[k].descriptorCount=1;
    b[k].descriptorType=k?VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    b[k].stageFlags=VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT; }
  VkDescriptorSetLayoutCreateInfo li={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount=G_UNITS+1; li.pBindings=b; G_TRY(vkCreateDescriptorSetLayout(dev,&li,NULL,&gdsl));
  VkPushConstantRange pc={VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,0,16};
  VkPipelineLayoutCreateInfo pl={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount=1; pl.pSetLayouts=&gdsl; pl.pushConstantRangeCount=1; pl.pPushConstantRanges=&pc;
  G_TRY(vkCreatePipelineLayout(dev,&pl,NULL,&gpl));
  VkDescriptorPoolSize ps[2]={{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,G_MAXSETS},
    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,G_MAXSETS*G_UNITS}};
  VkDescriptorPoolCreateInfo pi={VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets=G_MAXSETS; pi.poolSizeCount=2; pi.pPoolSizes=ps; G_TRY(vkCreateDescriptorPool(dev,&pi,NULL,&gpool));
  VkSamplerCreateInfo si={VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO}; G_TRY(vkCreateSampler(dev,&si,NULL,&gdsmp));
  /* Stand-ins for unbound units: they sample (0 0 0 1).  They take the last
   * two image handles, which clients never receive. */
  for(int k=0;k<2;k++){
    int i=g_image_new(2,0,1,1,1,1,k); G_NEED(i>=0,"stand-in image");
    GImg *g=&gimg[G_MAXIMG-2+k]; *g=gimg[i]; memset(&gimg[i],0,sizeof(gimg[i])); gdummy[k]=G_MAXIMG-2+k;
    G_NEED(g_begin(),"begin");
    VkClearColorValue black={{0,0,0,1}}; VkImageSubresourceRange r={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,g->layers};
    vkCmdClearColorImage(gcmd,g->img,VK_IMAGE_LAYOUT_GENERAL,&black,1,&r);
    G_NEED(g_submit(),"submit");
  }
  g_ready=1; return 1;
fail: return 0;
}

#define OP_IMAGE_CREATE 20
#define OP_IMAGE_WRITE 21
#define OP_IMAGE_COPY 22
#define OP_IMAGE_MIPMAP 23
#define OP_IMAGE_FREE 24
#define OP_SAMPLER_CREATE 25
#define OP_SAMPLER_FREE 26
#define OP_PIPELINE_CREATE 27
#define OP_PIPELINE_FREE 28
#define OP_DRAW_BATCH 29
#define OP_MS_COPY 30
#define OP_IMAGE_RESOLVE 31

/* u32 length; payload.  With the top bit of length set, the rest of it is the
 * length of a path and the payload is that file. */
static void handle_draw(uint32_t op){
  uint32_t n; uint8_t *p=NULL; size_t len=0; int ok=0, handle=-1, wants=0;
  if(!rd_u32(&n)) exit(0);
  if(n&0x80000000u){
    char path[4096]; n&=0x7fffffffu;
    if(!n||n>4095){ fprintf(stderr,"vkserver: bad path length %u\n",n); exit(2); }
    if(fread(path,1,n,stdin)!=n) exit(0);
    path[n]=0;
    int fd=open(path,O_RDONLY|O_NOFOLLOW|O_NONBLOCK); struct stat st;
    if(fd>=0 && fstat(fd,&st)==0 && S_ISREG(st.st_mode) && st.st_size>=0 && st.st_size<=G_MAXPAY){
      len=(size_t)st.st_size; p=malloc(len?len:1);
      size_t got=0; while(p && got<len){ ssize_t r=read(fd,p+got,len-got); if(r<=0) break; got+=(size_t)r; }
      if(p && got!=len){ free(p); p=NULL; }
    }
    if(fd>=0) close(fd);
  } else if(n<=G_MAXPAY && (p=malloc(n?n:1))){
    len=n; if(len && fread(p,1,len,stdin)!=len) exit(0);
  } else { /* drain */
    char junk[65536]; while(n){ size_t k=n<sizeof(junk)?n:sizeof(junk); if(fread(junk,1,k,stdin)!=k) exit(0); n-=(uint32_t)k; }
  }
  wants=op==OP_IMAGE_CREATE||op==OP_SAMPLER_CREATE||op==OP_PIPELINE_CREATE;
  if(p && !g_dead && g_init()){
    GCur c={p,len,0,0};
    if(op==OP_IMAGE_CREATE){
      uint32_t v[7]; for(int k=0;k<7;k++) v[k]=g_u32(&c);
      if(!c.bad && c.at==c.n) handle=g_image_new(v[0],v[1],v[2],v[3],v[4],v[5],v[6]);
      ok=handle>=0;
    }
    else if(op==OP_IMAGE_WRITE) ok=g_image_write(&c);
    else if(op==OP_IMAGE_COPY) ok=g_image_copy(&c);
    else if(op==OP_IMAGE_MIPMAP) ok=g_mipmap(&c);
    else if(op==OP_IMAGE_FREE){ uint32_t h=g_u32(&c);
      if(!c.bad && c.at==c.n && h<G_MAXIMG-2 && gimg[h].used){ g_image_drop(&gimg[h]); ok=1; } }
    else if(op==OP_SAMPLER_CREATE){ handle=g_sampler_new(&c); ok=handle>=0; }
    else if(op==OP_SAMPLER_FREE){ uint32_t h=g_u32(&c);
      if(!c.bad && c.at==c.n && h<G_MAXSMP && gsmp[h].used){ vkDestroySampler(dev,gsmp[h].s,NULL); gsmp[h].used=0; ok=1; } }
    else if(op==OP_PIPELINE_CREATE){ handle=g_pipeline_new(&c); ok=handle>=0; }
    else if(op==OP_PIPELINE_FREE){ uint32_t h=g_u32(&c);
      if(!c.bad && c.at==c.n && h<G_MAXPIPE && gpipe[h].refs){ ok=1;
        if(!--gpipe[h].refs){ vkDestroyPipeline(dev,gpipe[h].pipe,NULL); free(gpipe[h].key); gpipe[h].key=NULL; } } }
    else if(op==OP_DRAW_BATCH) ok=g_batch(&c);
    else if(op==OP_MS_COPY) ok=g_ms_copy(&c);
    else if(op==OP_IMAGE_RESOLVE) ok=g_resolve_copy(&c);
  }
  free(p);
  wr_u32(ok?0:1); if(wants) wr_u32(ok?(uint32_t)handle:0);
  fflush(stdout);
}
