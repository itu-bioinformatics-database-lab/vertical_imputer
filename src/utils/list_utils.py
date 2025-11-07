def intersection(lst1, lst2):
    lst3 = [value for value in lst1 if value in lst2]
    return lst3


def jaccard_similarity(lst1: list, lst2: list) -> float:
    """
    Calculate the Jaccard similarity between two lists.
    """
    set1 = set(lst1)
    set2 = set(lst2)

    intersection_size = len(set1.intersection(set2))
    union_size = len(set1.union(set2))

    similarity = intersection_size / union_size if union_size != 0 else 0
    return similarity
