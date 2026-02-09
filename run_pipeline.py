#!/usr/bin/env python3
import subprocess
import yaml
import os
import re

def run_command(cmd, cwd=None):
    """运行命令并返回输出"""
    print(f"执行命令: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"返回码: {result.returncode}")
    if result.stdout:
        print(f"输出: {result.stdout}")
    return result

def get_sweep_id(output):
    """从wandb sweep命令输出中提取Sweep ID"""
    # 尝试匹配 Run sweep agent with: 行中的完整路径
    match_agent = re.search(r'Run sweep agent with: wandb agent ([^\s]+)', output)
    if match_agent:
        full_sweep_id = match_agent.group(1)
        print(f"从Run sweep agent with: 提取到完整路径: {full_sweep_id}")
        return full_sweep_id
    
    # 尝试匹配 View sweep at: URL 中的完整路径
    match_url = re.search(r'View sweep at: https://wandb.ai/([^/]+)/([^/]+)/sweeps/([^\s]+)', output)
    if match_url:
        entity, project, sweep_id = match_url.groups()
        full_sweep_id = f"{entity}/{project}/{sweep_id}"
        print(f"从URL提取到完整路径: {full_sweep_id}")
        return full_sweep_id
    
    # 尝试匹配 Created sweep with ID: 行中的ID
    match_id = re.search(r'Created sweep with ID: (\w+)', output)
    if match_id:
        sweep_id = match_id.group(1)
        print(f"提取到ID: {sweep_id}")
        # 尝试从URL中提取entity和project
        match_entity_project = re.search(r'https://wandb.ai/([^/]+)/([^/]+)/', output)
        if match_entity_project:
            entity, project = match_entity_project.groups()
            full_sweep_id = f"{entity}/{project}/{sweep_id}"
            print(f"组合完整路径: {full_sweep_id}")
            return full_sweep_id
        else:
            # 默认使用smiling项目
            return f"smiling/smiling/{sweep_id}"
    
    # 解析失败，打印原始输出
    print(f"解析失败，原始输出: {output}")
    raise Exception("无法从输出中提取Sweep ID")

def modify_train_config():
    """修改config/train.yaml文件，将use_action设置为true"""
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "train.yaml")
    print(f"修改配置文件: {config_path}")
    
    # 读取配置文件
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 修改use_action参数
    config['use_action'] = True
    
    # 写回配置文件
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    print("已将 config/train.yaml 中的 use_action 修改为 true")

def main():
    """主函数"""
    cwd = os.path.dirname(os.path.abspath(__file__))
    
    print("=" * 60)
    print("Step A: 运行 Cheetah 实验")
    print("=" * 60)
    
    # 步骤A: 运行Cheetah实验
    sweep_cmd = ["wandb", "sweep", "sweep_cheetah_lambda.yaml"]
    sweep_result = run_command(sweep_cmd, cwd=cwd)
    sweep_id = get_sweep_id(sweep_result.stdout)
    print(f"获取到 Sweep ID: {sweep_id}")
    
    agent_cmd = ["wandb", "agent", sweep_id, "--count", "7"]
    agent_result = run_command(agent_cmd, cwd=cwd)
    
    print("\n" + "=" * 60)
    print("Step B: 修改配置文件")
    print("=" * 60)
    
    # 步骤B: 修改配置文件
    modify_train_config()
    
    print("\n" + "=" * 60)
    print("Step C: 运行 Humanoid 实验")
    print("=" * 60)
    
    # 步骤C: 运行Humanoid实验
    sweep_cmd2 = ["wandb", "sweep", "sweep_humanoid_benchmark.yaml"]
    sweep_result2 = run_command(sweep_cmd2, cwd=cwd)
    sweep_id2 = get_sweep_id(sweep_result2.stdout)
    print(f"获取到 Sweep ID: {sweep_id2}")
    
    agent_cmd2 = ["wandb", "agent", sweep_id2, "--count", "5"]
    agent_result2 = run_command(agent_cmd2, cwd=cwd)
    
    print("\n" + "=" * 60)
    print("实验流水线执行完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()