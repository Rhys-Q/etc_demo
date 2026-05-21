#include <torch/extension.h>

#include <vector>

namespace etc_mvp {

std::vector<torch::Tensor> split_reduction(torch::Tensor a,
                                           int64_t schedule,
                                           int64_t num_workers,
                                           bool debug_enabled);

std::vector<torch::Tensor> moe_mvp(torch::Tensor x,
                                   torch::Tensor sorted_token_ids,
                                   torch::Tensor exp_indptr,
                                   torch::Tensor tile_experts,
                                   torch::Tensor tile_offsets,
                                   torch::Tensor w1,
                                   torch::Tensor w2,
                                   int64_t schedule,
                                   int64_t num_workers,
                                   int64_t block_t,
                                   int64_t activation,
                                   bool debug_enabled);

torch::Tensor event_tensor_selftest();
torch::Tensor dynamic_queue_selftest(int64_t capacity);

}  // namespace etc_mvp

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("split_reduction", &etc_mvp::split_reduction, "split-reduction ETC MVP");
  m.def("moe_mvp", &etc_mvp::moe_mvp, "simplified MoE ETC MVP");
  m.def("event_tensor_selftest", &etc_mvp::event_tensor_selftest, "Event Tensor runtime self-test");
  m.def("dynamic_queue_selftest", &etc_mvp::dynamic_queue_selftest, "dynamic queue self-test");
}
