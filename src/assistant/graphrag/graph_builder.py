"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    # TODO: узлы, рёбра с весами, проверка схемы, разбор встречных замен
    # raise NotImplementedError("Реализуйте build_graph")
    G = nx.DiGraph()
    G.graph['conflicts'] = 0
    for result in results:
        for entity in result.entities:
            if G.has_node(entity.node_id):
                G.nodes[entity.node_id]['sources'].add(result.chunk_id)
            else:
                G.add_node(entity.node_id,
                           type = entity.type, name = entity.name,
                           sources = set([result.chunk_id])
                )
        for relation in result.relations:
            subj, obj = relation.subject.node_id, relation.object.node_id
            if not relation.matches_schema():
                continue
            if G.has_edge(relation.subject.node_id,relation.object.node_id):
                G[subj][obj]['sources'].add(result.chunk_id)
                G[subj][obj]['weight'] = len(G[subj][obj]['sources'])
            else:
                G.add_edge(subj, obj, type=relation.type,
                           sources = set([result.chunk_id]),
                           weight = 1)
    for obj, subj in list(G.edges):
        if (obj, subj) in G.edges and  G.edges[obj, subj]['type'] == 'REPLACED_BY' and \
                (subj, obj) in G.edges and G.edges[subj, obj]['type'] == 'REPLACED_BY':
            w_os, w_so = G.edges[obj, subj]['weight'], G.edges[subj, obj]['weight']
            confl = []
            if w_os >= w_so:
                G.remove_edge(subj, obj)
            if w_so >= w_os:
                G.remove_edge(obj, subj)
            G.graph['conflicts'] += 1

    return G
