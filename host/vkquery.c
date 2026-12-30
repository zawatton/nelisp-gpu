/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Describe the Vulkan device vkserver would use, one "key value" line each.
   The device is picked by the rule of vkserver.c: NELISP_GPU_DEVICE, else
   the first discrete GPU, else the first device.  No logical device is
   created.  */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define NUMBER(key, value) printf ("%s %llu\n", key, (unsigned long long) (value))

int
main (void)
{
  VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
  ici.pApplicationInfo = &app;
  VkInstance instance;
  if (vkCreateInstance (&ici, NULL, &instance) != VK_SUCCESS)
    return 1;
  uint32_t count = 16;
  VkPhysicalDevice devices[16];
  if (vkEnumeratePhysicalDevices (instance, &count, devices) < 0 || !count)
    return 1;

  int pick = 0;
  const char *chosen = getenv ("NELISP_GPU_DEVICE");
  if (chosen)
    pick = atoi (chosen);
  else
    for (uint32_t i = 0; i < count; i++)
      {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties (devices[i], &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
          {
            pick = i;
            break;
          }
      }
  if (pick < 0 || pick >= (int) count)
    pick = 0;
  VkPhysicalDevice device = devices[pick];

  uint32_t n = 0;
  vkEnumerateDeviceExtensionProperties (device, NULL, &n, NULL);
  VkExtensionProperties *ext = malloc ((n ? n : 1) * sizeof *ext);
  if (!ext || vkEnumerateDeviceExtensionProperties (device, NULL, &n, ext) < 0)
    return 1;
  int dot = 0, float16 = 0, coopmat = 0;
  for (uint32_t i = 0; i < n; i++)
    {
      const char *name = ext[i].extensionName;
      if (!strcmp (name, "VK_KHR_shader_integer_dot_product"))
        dot = 1;
      if (!strcmp (name, "VK_KHR_shader_float16_int8"))
        float16 = 1;
      if (!strcmp (name, "VK_KHR_cooperative_matrix")
          || !strcmp (name, "VK_NV_cooperative_matrix"))
        coopmat = 1;
    }
  free (ext);

  VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dotf = {
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR
  };
  VkPhysicalDeviceShaderFloat16Int8FeaturesKHR f16 = {
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR
  };
  VkPhysicalDeviceFeatures2 features = {
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2
  };
  if (dot)
    features.pNext = &dotf;
  if (float16)
    {
      f16.pNext = features.pNext;
      features.pNext = &f16;
    }
  vkGetPhysicalDeviceFeatures2 (device, &features);

  VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR dotp = {
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES_KHR
  };
  VkPhysicalDeviceProperties2 properties = {
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
  };
  if (dot)
    properties.pNext = &dotp;
  vkGetPhysicalDeviceProperties2 (device, &properties);
  VkPhysicalDeviceLimits *l = &properties.properties.limits;

  VkQueueFamilyProperties families[32];
  uint32_t nq = 32;
  vkGetPhysicalDeviceQueueFamilyProperties (device, &nq, families);
  int compute = 0;
  for (uint32_t i = 0; i < nq; i++)
    if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
      compute = 1;

  VkPhysicalDeviceMemoryProperties memory;
  vkGetPhysicalDeviceMemoryProperties (device, &memory);
  unsigned long long local = 0;
  for (uint32_t i = 0; i < memory.memoryHeapCount; i++)
    if ((memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
        && memory.memoryHeaps[i].size > local)
      local = memory.memoryHeaps[i].size;

  printf ("name %s\n", properties.properties.deviceName);
  NUMBER ("vendor-id", properties.properties.vendorID);
  NUMBER ("device-id", properties.properties.deviceID);
  NUMBER ("api", properties.properties.apiVersion);
  NUMBER ("compute-queue", compute);
  NUMBER ("max-workgroup-size-x", l->maxComputeWorkGroupSize[0]);
  NUMBER ("max-workgroup-invocations", l->maxComputeWorkGroupInvocations);
  NUMBER ("push-constant-bytes", l->maxPushConstantsSize);
  NUMBER ("storage-buffers", l->maxPerStageDescriptorStorageBuffers);
  NUMBER ("shared-memory-bytes", l->maxComputeSharedMemorySize);
  NUMBER ("storage-buffer-range", l->maxStorageBufferRange);
  NUMBER ("device-local-bytes", local);
  NUMBER ("integer-dot", dot && dotf.shaderIntegerDotProduct);
  NUMBER ("dot8-accelerated",
          dot && dotp.integerDotProduct4x8BitPackedSignedAccelerated);
  NUMBER ("float16", float16 && f16.shaderFloat16);
  NUMBER ("cooperative-matrix", coopmat);
  vkDestroyInstance (instance, NULL);
  return 0;
}
