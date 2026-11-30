"""Сообщества графа и их сводки. Требование FR-3."""

import networkx as nx

from assistant.graphrag.extraction import TABLES
from assistant.infra.llm import SEED, LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    # TODO: снять направление рёбер, разбить с учётом weight, вернуть Community с номерами по порядку
    G = nx.Graph()
    G.add_nodes_from(graph.nodes)
    for edge in graph.edges:
        if edge in G.edges:
            G.edges[edge]['weight'] += graph.edges[edge]['weight']
        else:
            G.add_edge(*edge, weight=graph.edges[edge]['weight'])
    res = nx.community.louvain_communities(graph, seed=SEED)
    ans = []
    for i, com in enumerate(res):
        ans.append(Community(community_id=i, nodes=list(com)))
    return ans
    # raise NotImplementedError("Реализуйте detect_communities")

'''
для справки чтобы не подсматривать каждый раз в файл схем че тут у нас по типам)
class Community:
    community_id: int
    nodes: list[str]  # идентификаторы узлов графа
    summary: str = ""
'''


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    # TODO: собрать факты и подсчёты сообщества, попросить модель написать сводку
    # raise NotImplementedError("Реализуйте summarize_community")
    sys_prompt = f'''
    Твоя задача написать сообщества не длиннее 150 слов: какие сущности входят, 
    как связаны, что встречается чаще. Все слова после 150 будут обрезаны.

    {TABLES}

    Данные на вход подаются в формате:
    <левая сущность> <тип связи> <правая сущность> <количество упоминаний>
    '''
    # Tables это таблички с типами связей и типами сущностей. я хотел и в extraction их 
    # из сис промпта убрать и заменить переменной но тогда надо думать как это сделать чтобы 
    # старый кэш промптов продолжал работать и не пришлось всё перепромптить заново, 
    # а я думать сейчас не сильно хочу об этом.
    exa_inp = '''
    Model:AR-210 FAILED Component:пусковое реле 37
    ErrorCode:E-17 FIXED_BY Procedure:SP-104 1
    '''
    exa_ans = '''
    В модели AR-210 часто отказывает узел пусковое реле.
    Ошибка E-17 устраняется по регламенту SP-104.
    '''

    usr_prompt = ''

    for s_node in community.nodes:
        for o_node in community.nodes:
            if s_node == o_node:
                continue
            if (s_node, o_node) in graph.edges:
                edge_type = graph.edges[s_node, o_node]['type']
                edge_weight = graph.edges[s_node, o_node]['weight']
                usr_prompt += f'{s_node} {edge_type} {o_node} {edge_weight}\n'
    messages = [
        { 'role': 'system',    'content': sys_prompt },
        { 'role': 'user',      'content': exa_inp    },
        { 'role': 'assistant', 'content': exa_ans    },
        { 'role': 'user',      'content': usr_prompt },
    ]
    res = llm.chat(messages=messages).content
    res = ' '.join(res.split()[:150])
    return res

