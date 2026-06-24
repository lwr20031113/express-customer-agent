import streamlit as st
from openai import OpenAI

# ========== 1. 业务知识库（和报告内容完全一致） ==========
knowledge_text = """
【基础存放规则】
1. 快递入柜享有24小时免费存放时长，超过免费时长后，每12小时收取0.5元占用保管费，单次寄存最高封顶5元，不会无限累加费用。
2. 快递最长寄存时限为7天，7天后未取件包裹将被驿站工作人员取出，统一存放人工服务台。

【取件操作说明】
3. 取件支持两种方式：①在快递柜屏幕输入短信收到的6位数字取件码；②微信扫描柜体二维码，进入小程序一键开对应储物格。
4. 取件码有效期为48小时，过期取件码失效，可在小程序内重新获取新取件码。
5. 取件时柜门若无法自动弹出，可在小程序点击「柜门故障」，工作人员10分钟内到场处理。

【大件/特殊包裹规则】
6. 包裹单边长度超过60cm、重量大于20kg的大件快递，无法存入智能柜，统一存放线下人工驿站。
7. 生鲜、冷链、易碎贵重物品不建议投放智能柜，人工驿站提供常温/冷藏寄存分区。

【丢件、破损赔付流程】
8. 包裹丢失、外包装破损、内件损坏，可拨打客服热线1234567申请赔付登记。
9. 提交赔付需上传快递单号、破损实拍照片，工作人员24小时内电话回访核实理赔金额。
10. 人为暴力拆柜、用户自行错拿包裹不在赔付保障范围内。

【寄件&退件业务】
11. 智能柜仅支持收件存放，不支持直接寄快递，寄件需前往人工驿站填写面单。
12. 网购退货无法直接在快递柜操作，携带商品与订单前往人工驿站办理退件流程。

【使用时间与实名认证】
13. 快递柜全天24小时可自助取件，人工驿站服务时间为早7:00-晚22:00。
14. 首次使用小程序需完成手机号实名认证，未实名账号仅能查看取件码，无法开柜。
"""

# ========== 2. 大模型配置（密钥从私密配置读取，避免公开泄露） ==========
client = OpenAI(
    api_key=st.secrets["ARK_API_KEY"],
    base_url="https://ark.cn-beijing.volces.com/api/v3"
)
MODEL_NAME = "doubao-1-5-lite-32k-250115"

# ========== 3. 大模型调用函数 ==========
def chat_with_llm(user_query, chat_history):
    # 系统提示词：约束角色、回答规则，强制基于知识库回答，避免幻觉
    system_prompt = f"""
    你是校园快递柜专属智能客服，必须严格基于下方【业务知识库】回答用户问题，禁止编造知识库以外的内容。
    要求：语气亲切专业，回答简洁清晰，复杂问题分点说明；如果问题不在知识库范围内，礼貌告知用户咨询人工驿站。
    
    【业务知识库】
    {knowledge_text}
    """

    # 构建对话消息，包含系统提示+历史对话+当前问题
    messages = [{"role": "system", "content": system_prompt}]
    # 加入最近6轮历史对话，保留上下文记忆
    for role, content in chat_history[-6:]:
        if role == "user":
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "assistant", "content": content})
    # 加入当前用户提问
    messages.append({"role": "user", "content": user_query})

    # 调用大模型
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.3,  # 低温度保证回答稳定准确
            max_tokens=500
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"服务调用异常：{str(e)}，请稍后重试或咨询人工驿站。"

# ========== 4. 页面界面配置（和原版本完全一致） ==========
st.set_page_config(
    page_title="智能客服智能体",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 基于大模型的智能客服智能体")
st.subheader("校园快递柜咨询智能服务系统")
st.divider()

# 侧边栏知识库展示
with st.sidebar:
    st.header("📖 业务知识库")
    st.text_area("完整业务规则", value=knowledge_text, height=450, disabled=True)
    st.divider()
    st.info("操作提示：在下方输入框提问，机器人基于大模型智能回复")
    st.caption("· 已接入国产豆包大模型 · 支持多轮对话 ·")

# ========== 5. 多轮对话记忆 ==========
if "chat_records" not in st.session_state:
    st.session_state.chat_records = [("机器人", "您好！欢迎咨询校园快递柜相关业务，有任何问题都可以问我~")]

# 渲染历史对话
for role, msg in st.session_state.chat_records:
    with st.chat_message(role):
        st.markdown(msg)

# ========== 6. 用户交互与大模型应答 ==========
user_input = st.chat_input("请输入你的问题...")

if user_input:
    st.session_state.chat_records.append(("user", user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    # 调用大模型生成回复
    with st.chat_message("机器人"):
        with st.spinner("正在思考中..."):
            reply = chat_with_llm(user_input, st.session_state.chat_records)
            st.markdown(reply)
    
    st.session_state.chat_records.append(("机器人", reply))