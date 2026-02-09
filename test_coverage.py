import torch
import numpy as np
from algorithm.coverage import StateSpaceCoverage

# 测试状态空间覆盖率计算
def test_coverage_calculation():
    print("=== 测试状态空间覆盖率计算 ===")
    
    # 初始化覆盖率监测器
    state_dim = 10  # 假设状态维度为10
    coverage = StateSpaceCoverage(
        state_dim=state_dim,
        grid_size=8,
        enable_monitoring=True,  # 确保启用监测
        sample_freq=1,  # 每步更新
        monitor_indices=[2, 3, 4],  # 监测第3、4、5个维度
        fixed_min=[-5.0, -3.14, -3.14],
        fixed_max=[5.0, 3.14, 3.14]
    )
    
    print(f"初始覆盖率: {coverage.get_coverage_ratio()}")
    print(f"初始访问网格数: {len(coverage.visited_grids)}")
    print(f"总网格数: {coverage.total_grids}")
    
    # 生成一些随机状态并更新覆盖率
    batch_size = 100
    for step in range(1, 101):
        # 生成随机状态
        states = torch.randn(batch_size, state_dim)
        # 故意让监测维度在合理范围内
        states[:, 2] = torch.randn(batch_size) * 2  # 位置在[-5,5]附近
        states[:, 3] = torch.randn(batch_size) * 1.5  # 角度在[-3.14,3.14]附近
        states[:, 4] = torch.randn(batch_size) * 1.5  # 角度在[-3.14,3.14]附近
        
        # 更新覆盖率
        coverage.update(states, step)
        
        # 每10步打印一次结果
        if step % 10 == 0:
            coverage_ratio = coverage.get_coverage_ratio()
            visited_grids = len(coverage.visited_grids)
            print(f"步骤 {step}: 覆盖率 = {coverage_ratio:.4f}, 访问网格数 = {visited_grids}")
            
            # 检查覆盖率是否大于0
            if coverage_ratio > 0:
                print("✓ 覆盖率计算正常，大于0")
            else:
                print("✗ 覆盖率计算异常，仍为0")
    
    # 打印最终结果
    print("\n=== 最终结果 ===")
    final_metrics = coverage.get_metrics()
    for key, value in final_metrics.items():
        print(f"{key}: {value}")
    
    # 验证覆盖率是否正确计算
    if final_metrics['coverage_ratio'] > 0:
        print("\n🎉 测试通过！覆盖率计算正常工作。")
    else:
        print("\n❌ 测试失败！覆盖率计算仍然为0。")

if __name__ == "__main__":
    test_coverage_calculation()
