/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Device creation with the features the generated kernels declare.
 *
 * Besides Shader, the only capabilities they use are DotProduct and
 * DotProductInput4x8BitPacked (OpSDot), which need the
 * shaderIntegerDotProduct feature.  A device without it still gets a device;
 * only loading a dot-product kernel fails. */
#ifndef NELISP_GPU_VKFEATURES_H
#define NELISP_GPU_VKFEATURES_H
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

static VkResult vkx_create_device(VkPhysicalDevice pd, VkDeviceCreateInfo *dci,
                                  VkDevice *dev, int *has_dot){
  VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dot={
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR};
  static const char *ext[]={VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME};
  uint32_t n=0; int found=0;
  vkEnumerateDeviceExtensionProperties(pd,NULL,&n,NULL);
  VkExtensionProperties *p=malloc((n?n:1)*sizeof(*p));
  if(p && vkEnumerateDeviceExtensionProperties(pd,NULL,&n,p)==VK_SUCCESS)
    for(uint32_t i=0;i<n;i++) if(!strcmp(p[i].extensionName,ext[0])) found=1;
  free(p);
  if(found){
    VkPhysicalDeviceFeatures2 f={VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f.pNext=&dot; vkGetPhysicalDeviceFeatures2(pd,&f);
  }
  *has_dot=found && dot.shaderIntegerDotProduct;
  if(*has_dot){ dci->enabledExtensionCount=1; dci->ppEnabledExtensionNames=ext;
    dot.pNext=NULL; dci->pNext=&dot; }
  VkResult r=vkCreateDevice(pd,dci,NULL,dev);
  dci->pNext=NULL;
  return r;
}

/* Non-zero if the module declares the DotProduct capability. */
static int vkx_needs_dot(const uint32_t *spv, size_t nwords){
  for(size_t i=5;i+1<nwords;){
    uint32_t len=spv[i]>>16, op=spv[i]&0xffffu;
    if(op!=17 /* OpCapability */ || len<2) break;
    if(spv[i+1]==6019 /* DotProduct */) return 1;
    i+=len;
  }
  return 0;
}
#endif
