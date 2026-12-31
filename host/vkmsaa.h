/* Move all samples of a 4-sample colour and depth+stencil image pair to or from
 * a resident buffer; Vulkan cannot copy them.  Included by vkdraw.h.
 * Three words per sample, see tools/gen-msaa-spv.py. */
#include "vkmsaa_spv.h"

static VkDescriptorSetLayout ms_dsl; static VkPipelineLayout ms_pl; static VkDescriptorPool ms_pool;
static VkPipeline ms_read,ms_write[4][3];

static VkShaderModule g_ms_module(const uint32_t *code,size_t bytes){
  VkShaderModuleCreateInfo mi={VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; mi.codeSize=bytes; mi.pCode=code;
  VkShaderModule m=VK_NULL_HANDLE;
  return vkCreateShaderModule(dev,&mi,NULL,&m)==VK_SUCCESS?m:VK_NULL_HANDLE;
}

static int g_ms_pipelines(VkRenderPass pass){
  static int ready;
  if(ready) return ready>0;
  ready=-1;
  VkShaderModule mr=g_ms_module(g_msaa_read_spv,sizeof(g_msaa_read_spv)),
    mv=g_ms_module(g_msaa_vertex_spv,sizeof(g_msaa_vertex_spv)),
    mf=g_ms_module(g_msaa_write_spv,sizeof(g_msaa_write_spv));
  G_NEED(mr&&mv&&mf,"multisample modules");
  VkDescriptorSetLayoutBinding b[4]; memset(b,0,sizeof(b));
  for(int k=0;k<4;k++){ b[k].binding=k; b[k].descriptorCount=1;
    b[k].descriptorType=k<3?VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b[k].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT|VK_SHADER_STAGE_FRAGMENT_BIT; }
  VkDescriptorSetLayoutCreateInfo li={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount=4; li.pBindings=b; G_TRY(vkCreateDescriptorSetLayout(dev,&li,NULL,&ms_dsl));
  VkPushConstantRange pc={VK_SHADER_STAGE_COMPUTE_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,0,16};
  VkPipelineLayoutCreateInfo pl={VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount=1; pl.pSetLayouts=&ms_dsl; pl.pushConstantRangeCount=1; pl.pPushConstantRanges=&pc;
  G_TRY(vkCreatePipelineLayout(dev,&pl,NULL,&ms_pl));
  VkDescriptorPoolSize ps[2]={{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,3},{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1}};
  VkDescriptorPoolCreateInfo pi={VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets=1; pi.poolSizeCount=2; pi.pPoolSizes=ps; G_TRY(vkCreateDescriptorPool(dev,&pi,NULL,&ms_pool));
  VkComputePipelineCreateInfo cp={VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cp.stage=(VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,0,0,
    VK_SHADER_STAGE_COMPUTE_BIT,mr,"main",0};
  cp.layout=ms_pl; G_TRY(vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&cp,NULL,&ms_read));
  VkPipelineShaderStageCreateInfo st[2]={
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,0,0,VK_SHADER_STAGE_VERTEX_BIT,mv,"main",0},
    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,0,0,VK_SHADER_STAGE_FRAGMENT_BIT,mf,"main",0}};
  VkPipelineVertexInputStateCreateInfo vi={VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo ia={VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  ia.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo vp={VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  vp.viewportCount=1; vp.scissorCount=1;
  VkPipelineRasterizationStateCreateInfo rs={VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  rs.lineWidth=1;
  VkDynamicState dy[3]={VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR,VK_DYNAMIC_STATE_STENCIL_WRITE_MASK};
  VkPipelineDynamicStateCreateInfo ds={VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  ds.dynamicStateCount=3; ds.pDynamicStates=dy;
  /* Pipeline [s][0] writes the colour and a zero stencil of sample s, [s][1]
   * its depth, [s][2] sets one stencil bit. */
  for(int s=0;s<4;s++) for(int kind=0;kind<3;kind++){
    VkSampleMask mask=1u<<s;
    VkPipelineMultisampleStateCreateInfo ms={VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples=VK_SAMPLE_COUNT_4_BIT; ms.pSampleMask=&mask;
    VkStencilOpState so={VK_STENCIL_OP_KEEP,VK_STENCIL_OP_REPLACE,VK_STENCIL_OP_KEEP,VK_COMPARE_OP_ALWAYS,
      255,255,kind==2?255u:0u};
    VkPipelineDepthStencilStateCreateInfo d={VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    d.depthTestEnable=d.depthWriteEnable=kind==1; d.depthCompareOp=VK_COMPARE_OP_ALWAYS;
    d.stencilTestEnable=kind!=1; d.front=d.back=so;
    VkPipelineColorBlendAttachmentState ba={0}; ba.colorWriteMask=kind?0:15;
    VkPipelineColorBlendStateCreateInfo cb={VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount=1; cb.pAttachments=&ba;
    VkGraphicsPipelineCreateInfo gp={VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gp.stageCount=2; gp.pStages=st; gp.pVertexInputState=&vi; gp.pInputAssemblyState=&ia; gp.pViewportState=&vp;
    gp.pRasterizationState=&rs; gp.pMultisampleState=&ms; gp.pDepthStencilState=&d; gp.pColorBlendState=&cb;
    gp.pDynamicState=&ds; gp.layout=ms_pl; gp.renderPass=pass;
    G_TRY(vkCreateGraphicsPipelines(dev,VK_NULL_HANDLE,1,&gp,NULL,&ms_write[s][kind]));
  }
  ready=1;
fail:
  if(mr) vkDestroyShaderModule(dev,mr,NULL);
  if(mv) vkDestroyShaderModule(dev,mv,NULL);
  if(mf) vkDestroyShaderModule(dev,mf,NULL);
  return ready>0;
}

/* color_handle depth_handle resident direction(0 image to buffer, 1 back).
 * Back, a depth is written only where bit 31 of its word is set. */
static int g_ms_copy(GCur *c){
  uint32_t ch=g_u32(c),dh=g_u32(c),rh=g_u32(c),dir=g_u32(c);
  GImg *col=g_get_img(ch),*dep=g_get_img(dh);
  VkImageView v[4]={0,0,0,0}; VkFramebuffer fb=VK_NULL_HANDLE; int ok=0;
  G_NEED(!c->bad && c->at==c->n && dir<=1 && col && dep && col->samples==4 && dep->samples==4
         && col->kind==0 && col->fmt==0 && dep->kind==1 && col->w==dep->w && col->h==dep->h,"multisample copy");
  G_NEED(gdsfmt==VK_FORMAT_D24_UNORM_S8_UINT && (glim.sampledImageColorSampleCounts
         & glim.sampledImageDepthSampleCounts & glim.sampledImageStencilSampleCounts & VK_SAMPLE_COUNT_4_BIT),
         "4-sample images cannot be sampled");
  G_NEED(rh<(uint32_t)nres && res[rh].used && (uint64_t)col->w*col->h*12<=res[rh].size,"multisample buffer");
  VkRenderPass pass=g_pass(0,1,4); G_NEED(pass && g_ms_pipelines(pass),"multisample pipelines");
  VkImageViewCreateInfo vi={VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.viewType=VK_IMAGE_VIEW_TYPE_2D;
  const VkImage img[4]={col->img,dep->img,dep->img,col->rimg};
  const VkImageAspectFlags aspect[4]={VK_IMAGE_ASPECT_COLOR_BIT,VK_IMAGE_ASPECT_DEPTH_BIT,
    VK_IMAGE_ASPECT_STENCIL_BIT,VK_IMAGE_ASPECT_COLOR_BIT};
  for(int k=0;k<4;k++){ vi.image=img[k]; vi.format=k==1||k==2?gdsfmt:VK_FORMAT_R8G8B8A8_UNORM;
    vi.subresourceRange=(VkImageSubresourceRange){aspect[k],0,1,0,1};
    G_TRY(vkCreateImageView(dev,&vi,NULL,&v[k])); }
  VkDescriptorSet set; G_TRY(vkResetDescriptorPool(dev,ms_pool,0));
  VkDescriptorSetAllocateInfo ai={VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool=ms_pool; ai.descriptorSetCount=1; ai.pSetLayouts=&ms_dsl;
  G_TRY(vkAllocateDescriptorSets(dev,&ai,&set));
  VkDescriptorImageInfo ii[3]; VkDescriptorBufferInfo bi={res[rh].buf,0,VK_WHOLE_SIZE};
  VkWriteDescriptorSet w[4]; memset(w,0,sizeof(w));
  for(int k=0;k<4;k++){ w[k].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[k].dstSet=set; w[k].dstBinding=k;
    w[k].descriptorCount=1;
    w[k].descriptorType=k<3?VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    if(k<3){ ii[k]=(VkDescriptorImageInfo){gdsmp,v[k],VK_IMAGE_LAYOUT_GENERAL}; w[k].pImageInfo=&ii[k]; }
    else w[k].pBufferInfo=&bi; }
  vkUpdateDescriptorSets(dev,4,w,0,NULL);
  if(dir){
    VkImageView at[3]={v[0],v[1],v[3]};
    VkFramebufferCreateInfo fi={VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fi.renderPass=pass; fi.attachmentCount=3; fi.pAttachments=at; fi.width=col->w; fi.height=col->h; fi.layers=1;
    G_TRY(vkCreateFramebuffer(dev,&fi,NULL,&fb));
  }
  G_NEED(g_begin(),"begin");
  g_barrier(gcmd);
  VkPipelineBindPoint bp=dir?VK_PIPELINE_BIND_POINT_GRAPHICS:VK_PIPELINE_BIND_POINT_COMPUTE;
  vkCmdBindDescriptorSets(gcmd,bp,ms_pl,0,1,&set,0,NULL);
  uint32_t push[4]={col->w,0,0,0};
  VkShaderStageFlags stages=VK_SHADER_STAGE_COMPUTE_BIT|VK_SHADER_STAGE_FRAGMENT_BIT;
  vkCmdPushConstants(gcmd,ms_pl,stages,0,16,push);
  if(!dir){
    vkCmdBindPipeline(gcmd,bp,ms_read);
    vkCmdDispatch(gcmd,col->w,col->h,4);
  } else {
    VkRenderPassBeginInfo rb={VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rb.renderPass=pass; rb.framebuffer=fb; rb.renderArea.extent=(VkExtent2D){col->w,col->h};
    vkCmdBeginRenderPass(gcmd,&rb,VK_SUBPASS_CONTENTS_INLINE);
    VkViewport view={0,0,(float)col->w,(float)col->h,0,1}; vkCmdSetViewport(gcmd,0,1,&view);
    vkCmdSetScissor(gcmd,0,1,&rb.renderArea);
    /* Per sample: colour, depth where asked for, then the eight stencil bits. */
    for(int s=0;s<4;s++) for(int b=-2;b<8;b++){
      int kind=b==-2?0:b==-1?1:2;
      vkCmdBindPipeline(gcmd,bp,ms_write[s][kind]);
      vkCmdSetStencilWriteMask(gcmd,VK_STENCIL_FACE_FRONT_AND_BACK,kind==2?1u<<b:255u);
      push[1]=(uint32_t)s; push[2]=b==-2?0:b==-1?0x80000000u:1u<<b; push[3]=b==-1?1u:2u;
      vkCmdPushConstants(gcmd,ms_pl,stages,0,16,push);
      vkCmdDraw(gcmd,3,1,0,0);
    }
    vkCmdEndRenderPass(gcmd);
  }
  g_barrier(gcmd);
  ok=g_submit();
fail:
  if(!g_dead){ if(fb) vkDestroyFramebuffer(dev,fb,NULL);
    for(int k=0;k<4;k++) if(v[k]) vkDestroyImageView(dev,v[k],NULL); }
  return ok;
}
