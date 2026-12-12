// bs2 fixed-size role classifier. Compute-only queue, no graphics or ROCm.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>
using u = uint32_t;
#define VK(call)                                                               \
  do {                                                                         \
    VkResult r = (call);                                                       \
    if (r != VK_SUCCESS)                                                       \
      throw std::runtime_error(std::string(#call) + " returned " +             \
                               std::to_string(r));                             \
  } while (0)
#define S(type, name, stype)                                                   \
  type name{};                                                                 \
  name.sType = VK_STRUCTURE_TYPE_##stype
#ifdef TRIPLE
static constexpr u nets = 3, bytes = 160u << 10;
static constexpr auto shaderfile = "/role3.spv";
#else
static constexpr u nets = 1, bytes = 64u << 10;
static constexpr auto shaderfile = "/role.spv";
#endif
static std::string error;
static VkInstance instance;
static VkPhysicalDevice gpu;
static VkDevice dev;
static VkQueue queue;
static VkBuffer buf;
static VkDeviceMemory mem;
static float *host;
static VkDescriptorSetLayout dsl;
static VkPipelineLayout layout;
static VkDescriptorPool pool;
static VkDescriptorSet ds;
static VkCommandPool cmdPool;
static VkCommandBuffer cmd;
static VkFence fence;
static VkPipeline role;
static unsigned long long dispatches = 0, submits = 0;
static char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
static VkPipeline pipeline(const std::string &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f)
    throw std::runtime_error("Cannot open " + path);
  size_t size = f.tellg();
  std::vector<u> code((size + 3) / 4);
  f.seekg(0);
  f.read((char *)code.data(), size);
  S(VkShaderModuleCreateInfo, sm, SHADER_MODULE_CREATE_INFO);
  sm.codeSize = size;
  sm.pCode = code.data();
  VkShaderModule shader;
  VK(vkCreateShaderModule(dev, &sm, nullptr, &shader));
  S(VkComputePipelineCreateInfo, pi, COMPUTE_PIPELINE_CREATE_INFO);
  pi.layout = layout;
  pi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pi.stage.module = shader;
  pi.stage.pName = "main";
  VkPipeline out;
  VK(vkCreateComputePipelines(dev, 0, 1, &pi, nullptr, &out));
  vkDestroyShaderModule(dev, shader, nullptr);
  return out;
}
extern "C" const char *vk_error() { return error.c_str(); }
extern "C" const char *vk_name() { return name; }
extern "C" unsigned long long vk_dispatches() { return dispatches; }
extern "C" unsigned long long vk_submits() { return submits; }
extern "C" int vk_start(const char *dir) {
  try {
    S(VkApplicationInfo, app, APPLICATION_INFO);
    app.apiVersion = VK_API_VERSION_1_1;
    app.pApplicationName = "bs2 role inference";
    S(VkInstanceCreateInfo, ci, INSTANCE_CREATE_INFO);
    ci.pApplicationInfo = &app;
    VK(vkCreateInstance(&ci, nullptr, &instance));
    u num = 0;
    VK(vkEnumeratePhysicalDevices(instance, &num, nullptr));
    std::vector<VkPhysicalDevice> devices(num);
    VK(vkEnumeratePhysicalDevices(instance, &num, devices.data()));
    u family = ~0u;
    for (auto pd : devices) {
      VkPhysicalDeviceProperties pr;
      vkGetPhysicalDeviceProperties(pd, &pr);
      if (pr.vendorID != 0x1002 ||
          pr.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
          !strstr(pr.deviceName, "780M") ||
          pr.limits.maxStorageBufferRange < bytes)
        continue;
      u nq;
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
      std::vector<VkQueueFamilyProperties> qs(nq);
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qs.data());
      for (u i = 0; i < nq; i++)
        if ((qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
            !(qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
          gpu = pd;
          family = i;
          std::snprintf(name, sizeof(name), "%s", pr.deviceName);
          break;
        }
      if (gpu)
        break;
    }
    if (!gpu)
      throw std::runtime_error(
          "Physical Radeon 780M with a dedicated compute queue required");
    float priority = 0.3f;
    S(VkDeviceQueueCreateInfo, qi, DEVICE_QUEUE_CREATE_INFO);
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    qi.queueFamilyIndex = family;
    S(VkDeviceCreateInfo, di, DEVICE_CREATE_INFO);
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    VK(vkCreateDevice(gpu, &di, nullptr, &dev));
    vkGetDeviceQueue(dev, family, 0, &queue);
    S(VkBufferCreateInfo, bi, BUFFER_CREATE_INFO);
    bi.size = bytes;
    bi.usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VK(vkCreateBuffer(dev, &bi, nullptr, &buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buf, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
    u type = ~0u;
    for (u i = 0; i < mp.memoryTypeCount; i++)
      if ((req.memoryTypeBits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & 7) == 7) {
        type = i;
        break;
      }
    if (type == ~0u)
      throw std::runtime_error(
          "No coherent, host-visible, device-local memory");
    S(VkMemoryAllocateInfo, ai, MEMORY_ALLOCATE_INFO);
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    VK(vkAllocateMemory(dev, &ai, nullptr, &mem));
    VK(vkBindBufferMemory(dev, buf, mem, 0));
    VK(vkMapMemory(dev, mem, 0, bytes, 0, (void **)&host));
    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                         1, VK_SHADER_STAGE_COMPUTE_BIT,
                                         nullptr};
    S(VkDescriptorSetLayoutCreateInfo, sl, DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    sl.bindingCount = 1;
    sl.pBindings = &binding;
    VK(vkCreateDescriptorSetLayout(dev, &sl, nullptr, &dsl));
    VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    S(VkPipelineLayoutCreateInfo, pl, PIPELINE_LAYOUT_CREATE_INFO);
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &dsl;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &pc;
    VK(vkCreatePipelineLayout(dev, &pl, nullptr, &layout));
    VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    S(VkDescriptorPoolCreateInfo, dp, DESCRIPTOR_POOL_CREATE_INFO);
    dp.maxSets = 1;
    dp.poolSizeCount = 1;
    dp.pPoolSizes = &sz;
    VK(vkCreateDescriptorPool(dev, &dp, nullptr, &pool));
    S(VkDescriptorSetAllocateInfo, da, DESCRIPTOR_SET_ALLOCATE_INFO);
    da.descriptorPool = pool;
    da.descriptorSetCount = 1;
    da.pSetLayouts = &dsl;
    VK(vkAllocateDescriptorSets(dev, &da, &ds));
    VkDescriptorBufferInfo db{buf, 0, bytes};
    S(VkWriteDescriptorSet, wr, WRITE_DESCRIPTOR_SET);
    wr.dstSet = ds;
    wr.dstBinding = 0;
    wr.descriptorCount = 1;
    wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wr.pBufferInfo = &db;
    vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);
    role = pipeline(std::string(dir) + shaderfile);
    S(VkCommandPoolCreateInfo, cp, COMMAND_POOL_CREATE_INFO);
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = family;
    VK(vkCreateCommandPool(dev, &cp, nullptr, &cmdPool));
    S(VkCommandBufferAllocateInfo, ca, COMMAND_BUFFER_ALLOCATE_INFO);
    ca.commandPool = cmdPool;
    ca.commandBufferCount = 1;
    VK(vkAllocateCommandBuffers(dev, &ca, &cmd));
    S(VkFenceCreateInfo, fi, FENCE_CREATE_INFO);
    VK(vkCreateFence(dev, &fi, nullptr, &fence));
    return 0;
  } catch (const std::exception &e) {
    error = e.what();
    return -1;
  }
}
static void begin() {
  VK(vkResetCommandBuffer(cmd, 0));
  S(VkCommandBufferBeginInfo, info, COMMAND_BUFFER_BEGIN_INFO);
  info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  VK(vkBeginCommandBuffer(cmd, &info));
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                          &ds, 0, nullptr);
}
static void barrier(VkPipelineStageFlags src, VkPipelineStageFlags dst,
                    VkAccessFlags a, VkAccessFlags b) {
  S(VkMemoryBarrier, mb, MEMORY_BARRIER);
  mb.srcAccessMask = a;
  mb.dstAccessMask = b;
  vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
}
static void submit() {
  // Include dependencies across command buffers as well as host readback.
  barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_SHADER_WRITE_BIT,
          VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
              VK_ACCESS_SHADER_WRITE_BIT);
  VK(vkEndCommandBuffer(cmd));
  S(VkSubmitInfo, si, SUBMIT_INFO);
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd;
  VK(vkResetFences(dev, 1, &fence));
  VK(vkQueueSubmit(queue, 1, &si, fence));
  VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ull));
  ++submits;
}

// Buffer: normalized-feature parameters, layers A/B/C and biases, input, output.
static constexpr u weights = nets*(63+63+63*80+80+80*48+48+48*6+6);
static constexpr u input = 74*63, output = nets*74*6;
static_assert((weights+input+output)*sizeof(float) <= bytes);
extern "C" int set_weights(const float* data, u n) {
  if (!dev || n!=weights) return -1;
  std::memcpy(host,data,n*sizeof(float)); return 0;
}
extern "C" int infer(const float* in, float* out) {
  try {
    if(!dev) throw std::runtime_error("No GPU");
    std::memcpy(host+weights,in,input*sizeof(float));
    begin();
    barrier(VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_HOST_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,role);
    vkCmdDispatch(cmd,74,nets,1); ++dispatches; submit();
    std::memcpy(out,host+weights+input,output*sizeof(float));
    return 0;
  } catch(const std::exception &e) { error=e.what();return -1; }
}
// Successful CLI jobs have already completed every fence. On a device-lost
// error the caller instead exits, never trying to submit or wait again.
extern "C" void vk_finish() {
  if (!dev)
    return;
  vkDestroyCommandPool(dev, cmdPool, nullptr);
  vkDestroyFence(dev, fence, nullptr);
  vkDestroyPipeline(dev, role, nullptr);
  vkDestroyDescriptorPool(dev, pool, nullptr);
  vkDestroyPipelineLayout(dev, layout, nullptr);
  vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
  vkUnmapMemory(dev, mem);
  vkDestroyBuffer(dev, buf, nullptr);
  vkFreeMemory(dev, mem, nullptr);
  vkDestroyDevice(dev, nullptr);
  vkDestroyInstance(instance, nullptr);
  instance = VK_NULL_HANDLE;
  gpu = VK_NULL_HANDLE;
  dev = VK_NULL_HANDLE;
  host = nullptr;
  dispatches = 0;
  submits = 0;
}
