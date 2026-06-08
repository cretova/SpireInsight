from collections import Counter
from typing import List, Dict, Any

# 直接导入我们之前封装好的单例对齐工具
# 只要引入这一行，底层就会自动复用已加载的 NER 和 BGE 模型，速度极快
from agents.main_agent.entity_alignment_tool import entity_alignment

# =====================================================================
# 核心功能：基于 Search Agent 返回结果的高频实体统计
# =====================================================================
def get_top_entities_from_search_results(search_json_data: Dict[str, Any], top_k: int = 3) -> List[str]:
    """
    接收 Search Agent 返回的标准化 JSON 数据，提取并统计出现频次最高的标准实体。
    
    参数:
    - search_json_data: steam_search_agent.run() 返回的字典
    - top_k: 需要返回的前几个最高频实体 (默认提取前 3 个核心词)
    
    返回:
    - List[str]: 高频标准实体名称列表
    """
    
    # 1. 基础容错防呆检查
    if not search_json_data or search_json_data.get("search_status") in ["no_results_found", "database_error"]:
        print("⚠️ [频次统计] 传入的检索数据为空或存在异常，跳过统计。")
        return []
        
    results = search_json_data.get("results", [])
    if not results:
        return []

    print(f"📊 [频次统计] 正在对 {len(results)} 条底层评论进行本地 NER 扫描与归一化...")
    
    # 2. 初始化全局频次计数器
    entity_counter = Counter()

    # 3. 遍历每一条物理评论
    for row in results:
        # 优先使用语义增强后的文本 (如果有)，否则降级使用原始文本
        text = row.get("enhanced_text")
        if not text:
            text = row.get("original_text", "")
            
        if not text:
            continue
            
        # 4. 调用实体对齐核心函数 (返回该条评论中去重后的标准实体 List)
        # 注意：这里采用的是“文档频率(DF)”而非“词频(TF)”的统计逻辑。
        # 即：一条评论里即便提到了 10 次“门扉”，也只算该评论涉及了“门扉”这个话题 1 次，
        # 这在舆情分析中能有效防止单条极端评论刷榜。
        aligned_entities = entity_alignment(text)
        
        # 5. 计入全局 Counter
        entity_counter.update(aligned_entities)

    # 6. 提取频次最高的 Top K 实体
    # most_common 返回格式为: [('门扉', 15), ('静默猎手', 12), ('无限流', 8)]
    top_entities_with_counts = entity_counter.most_common(top_k)
    
    # 我们只需要实体名称，剥离频次数字
    top_entity_names = [entity for entity, count in top_entities_with_counts]
    
    if top_entity_names:
        print(f"✅ [频次统计] 扫描完成！挖掘出当前探讨热度最高的核心词汇: {top_entity_names}")
    else:
        print("🔍 [频次统计] 扫描完成，但未在文本中识别到任何已知实体。")
        
    return top_entity_names


# =====================================================================
# 模块测试入口
# =====================================================================
if __name__ == "__main__":
    print("====== 正在执行 Entity Frequency Tool 模块自我诊断 ======")
    
    # 模拟 search_agent 返回的数据结构
    mock_search_data = {
        "search_status": "success",
        "data_count": 3,
        "results": [
            {"original_text": "今天更新后，门 扉 吞噬者这个事件简直阴间，老玩家都被坑死了！"},
            {"original_text": "玩了500小时，猎人遇到门扉事件基本直接宣告重开，数值太超模。猎手这职业废了。"},
            {"original_text": "只有我觉得毒流打门扉还是挺好打的吗？主要是别拿臃肿的牌。"}
        ]
    }
    
    # 提取前 2 个高频词
    top_words = get_top_entities_from_search_results(mock_search_data, top_k=2)
    print(f"\n[诊断结果]: 提取出的 Top 2 实体为 -> {top_words}")