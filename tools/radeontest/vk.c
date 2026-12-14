// How fast a graphics chip multiplies int8 matrices the size of the model's, with Vulkan. vk <shader.spv> <seconds> <tokens>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#define CK(x) do { VkResult e_ = (x); if (e_) { printf("%s: error %d (line %d)\n", #x, e_, __LINE__); exit(1); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static VkDevice d; static VkPhysicalDevice pd;
static void *buf(size_t n, VkBuffer *b) {
  VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT}; CK(vkCreateBuffer(d, &bi, 0, b));
  VkMemoryRequirements r; vkGetBufferMemoryRequirements(d, *b, &r); VkPhysicalDeviceMemoryProperties m; vkGetPhysicalDeviceMemoryProperties(pd, &m);
  int t = -1; // cached for the processor: what an engine would share
  for (int i = 0; i < (int)m.memoryTypeCount; i++) { int f = m.memoryTypes[i].propertyFlags; if (r.memoryTypeBits >> i & 1 && (f & 2) && (f & 4) && (f & 8)) { t = i; break; } }
  VkMemoryAllocateInfo a = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = r.size, .memoryTypeIndex = t}; VkDeviceMemory mem; CK(vkAllocateMemory(d, &a, 0, &mem));
  CK(vkBindBufferMemory(d, *b, mem, 0)); void *p; CK(vkMapMemory(d, mem, 0, n, 0, &p)); return p;
}
int main(int c, char **v) {
  double secs = atof(v[2]); unsigned n = atoi(v[3]), rows = 8192, cols = 2048, mats = 32;
  VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3}; VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai}; VkInstance in; CK(vkCreateInstance(&ii, 0, &in));
  unsigned np = 8; VkPhysicalDevice ps[8]; vkEnumeratePhysicalDevices(in, &np, ps); VkPhysicalDeviceProperties pr;
  for (unsigned i = 0; i < np; i++) { vkGetPhysicalDeviceProperties(ps[i], &pr); if (pr.vendorID == 0x1002) { pd = ps[i]; break; } }
  if (!pd) { puts("no AMD device"); return 1; } printf("%s\n", pr.deviceName);
  unsigned nq = 8, q = 0; VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp); for (unsigned i = 0; i < nq; i++) if ((qp[i].queueFlags & 2) && !(qp[i].queueFlags & 1)) q = i; // compute only
  float pri = 1; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = q, .queueCount = 1, .pQueuePriorities = &pri};
  VkPhysicalDeviceVulkan13Features f3 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .shaderIntegerDotProduct = 1};
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f3, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi}; CK(vkCreateDevice(pd, &di, 0, &d)); VkQueue Q; vkGetDeviceQueue(d, q, 0, &Q);
  VkBuffer b[3]; size_t mb = (size_t)rows * cols; signed char *W = buf(mb * mats, b), *X = buf((size_t)n * cols, b + 1); float *Y = buf((size_t)n * rows * 4, b + 2);
  unsigned s = 1; for (size_t i = 0; i < mb * mats; i += 4) { s = s * 1664525 + 1013904223; unsigned z = s ^ s >> 15; memcpy(W + i, &z, 4); } for (size_t i = 0; i < (size_t)n * cols; i++) { s = s * 1664525 + 1013904223; X[i] = s >> 23; }
  VkDescriptorSetLayoutBinding lb[3]; for (int i = 0; i < 3; i++) lb[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
  VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = lb}; VkDescriptorSetLayout L; CK(vkCreateDescriptorSetLayout(d, &li, 0, &L));
  VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16}; VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &L, .pushConstantRangeCount = 1, .pPushConstantRanges = &pc}; VkPipelineLayout PL; CK(vkCreatePipelineLayout(d, &pi, 0, &PL));
  static unsigned code[1 << 16]; FILE *f = fopen(v[1], "rb"); size_t cn = fread(code, 1, sizeof code, f); VkShaderModuleCreateInfo si = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = cn, .pCode = code}; VkShaderModule S; CK(vkCreateShaderModule(d, &si, 0, &S));
  VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = S, .pName = "main"}, .layout = PL}; VkPipeline PP; CK(vkCreateComputePipelines(d, 0, 1, &ci, 0, &PP));
  VkDescriptorPoolSize zs = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}; VkDescriptorPoolCreateInfo po = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &zs}; VkDescriptorPool DP; CK(vkCreateDescriptorPool(d, &po, 0, &DP));
  VkDescriptorSetAllocateInfo da = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = DP, .descriptorSetCount = 1, .pSetLayouts = &L}; VkDescriptorSet DS; CK(vkAllocateDescriptorSets(d, &da, &DS));
  for (int i = 0; i < 3; i++) { VkDescriptorBufferInfo bf = {b[i], 0, VK_WHOLE_SIZE}; VkWriteDescriptorSet w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = DS, .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bf}; vkUpdateDescriptorSets(d, 1, &w, 0, 0); }
  VkCommandPoolCreateInfo cp = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = q}; VkCommandPool CP; CK(vkCreateCommandPool(d, &cp, 0, &CP)); VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = CP, .commandBufferCount = 2}; VkCommandBuffer cb[2]; CK(vkAllocateCommandBuffers(d, &ca, cb));
  for (int k = 0; k < 2; k++) { // all matrices in turn, and only the first (for the check and the cost of a small job)
    VkCommandBufferBeginInfo be = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; vkBeginCommandBuffer(cb[k], &be); vkCmdBindPipeline(cb[k], VK_PIPELINE_BIND_POINT_COMPUTE, PP); vkCmdBindDescriptorSets(cb[k], VK_PIPELINE_BIND_POINT_COMPUTE, PL, 0, 1, &DS, 0, 0);
    for (unsigned m = 0; m < (k ? 1 : mats); m++) { unsigned p[4] = {rows, cols / 16, n, (unsigned)(m * (mb / 16))}; vkCmdPushConstants(cb[k], PL, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, p); vkCmdDispatch(cb[k], rows / 64, n / (c > 4 ? atoi(v[4]) : 64), 1);
      VkMemoryBarrier br = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT}; vkCmdPipelineBarrier(cb[k], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &br, 0, 0, 0, 0); }
    CK(vkEndCommandBuffer(cb[k])); }
  VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence F; CK(vkCreateFence(d, &fi, 0, &F));
  #define RUN(k) do { VkSubmitInfo su = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb[k]}; CK(vkQueueSubmit(Q, 1, &su, F)); CK(vkWaitForFences(d, 1, &F, 1, ~0ull)); CK(vkResetFences(d, 1, &F)); } while (0)
  RUN(1); int bad = 0; for (int i = 0; i < 4000; i++) { unsigned t = (i * 7919u) % n, r = (i * 104729u) % rows; int a = 0; for (unsigned k = 0; k < cols; k++) a += W[(size_t)r * cols + k] * X[(size_t)t * cols + k]; bad += a != (int)Y[(size_t)t * rows + r]; }
  printf("4000 sums checked: %d wrong\n", bad); if (bad) return 1;
  double t = now(); for (int i = 0; i < 20; i++) RUN(1); double one = (now() - t) / 20; double all = 0, left = now() + secs, rep = now(); long runs = 0; t = now();
  while (now() < left) { RUN(0); runs++; if (now() - rep > 5) { all = now() - t; printf("  %.0f G products/s\n", 1e-9 * runs * mats * mb * n / all); fflush(stdout); rep = now(); } }
  all = now() - t; printf("%u tokens a job: %.0f G products a second, weights at %.1f GB/s; one matrix alone: %.2f ms (%.2f within a list)\n", n, 1e-9 * runs * mats * mb * n / all, 1e-9 * runs * mats * mb / all, one * 1e3, all / runs / mats * 1e3); fflush(stdout); _exit(0);
}
