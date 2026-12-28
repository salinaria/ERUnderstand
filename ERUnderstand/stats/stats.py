import json
import csv
import os
import re


def analyze_diagram(name,diagram):
    stats = {
        "Diagram Number": name,
        "entities": 0,
        "relationships": 0,
        "attributes": 0,
        "weak_entities": 0,
        "weak_relationships": 0,
        "n_ary": 0,
        "unary": 0,
        "IsA": 0,
        "derived": 0,
        "composite": 0,
        "multivalued": 0,
        "primary_keys": 0,
        "total": 0,
    }   

    # Count entities and their attributes
    entities = diagram.get("entities", {})
    stats["entities"] = len(entities)

    for entity_name, entity_info in entities.items():
        # Attributes
        stats["attributes"] += len(entity_info.get("attributes", []))
        # Composite attributes
        if "composite" in entity_info:
            stats["composite"] += len(entity_info["composite"])
            stats["attributes"] += len(entity_info["composite"])
            for attr in entity_info["composite"].keys():
                stats["attributes"] += len(entity_info["composite"][attr])
                    
        # Multivalued attributes
        if "multivalued" in entity_info:
            stats["multivalued"] += len(entity_info["multivalued"])
            stats["attributes"] += len(entity_info["multivalued"])
        # Derivd attributes
        if "derived" in entity_info:
            stats["derived"] += len(entity_info['derived'])
            stats["attributes"] += len(entity_info['derived'])
        # Primary keys
        if "primary_keys" in entity_info:
            stats["primary_keys"] += len(entity_info["primary_keys"])
        
        # Weak entities
        if entity_info.get("weak", True):
            stats["weak_entities"] += 1


    # Count relationships
    relationships = diagram.get("relationships", [])

    for rel in relationships:
        involved_entities = rel.get("entities", [])
        stats["attributes"] += len(rel.get("attributes", []))
        if len(involved_entities) == 2:
            if len(involved_entities) == 1:
                stats["unary"] += 1
            if involved_entities[0] == involved_entities[1]:
                stats["unary"] += 1
        elif len(involved_entities) > 2 and "isa" not in rel.get("name", "").lower(): 
            stats["n_ary"] += 1

        # Attributes in relationships
        stats["attributes"] += len(rel.get("attributes", []))

        # Check for IsA relationship (heuristic: name contains "IsA" or similar)
        if 'rel_name' in rel:
            stats["IsA"] += 1
        else:
            stats["relationships"] += 1  # Count as regular relationship if not IsA

        if 'weak' in rel and rel['weak']:
            stats["weak_relationships"] += 1

    for key in stats:
        if key != "Diagram Number" and key != "total":
            stats["total"] += stats[key]
            final_stats[key] += stats[key]
    return stats

def load_json(file_path):
    with open(file_path, 'r') as file:
        return json.load(file)



final_stats = {
    "Diagram Number": 'Sum',
    "entities": 0,
    "relationships": 0,
    "attributes": 0,
    "weak_entities": 0,
    "weak_relationships": 0,
    "n_ary": 0,
    "unary": 0,
    "IsA": 0,
    "derived": 0,
    "composite": 0,
    "multivalued": 0,
    "primary_keys": 0,
    "total": 0,
}

stats = {
    "Diagram Number": '',
    "entities": 0,
    "relationships": 0,
    "attributes": 0,
    "weak_entities": 0,
    "weak_relationships": 0,
    "n_ary": 0,
    "unary": 0,
    "IsA": 0,
    "derived": 0,
    "composite": 0,
    "multivalued": 0,
    "primary_keys": 0,
    "total": 0,
}
path1 = './Dataset/Real-world/JSON/Books-JSON/'
path2 = 'Dataset/stats/stats_Books.csv'

with open(path2, 'w', newline='') as csvfile:
                writer1 = csv.DictWriter(csvfile, fieldnames=stats.keys())
                writer1.writeheader()
    
for file_name in os.listdir(path1 + '/'):
    print(file_name)
    file = load_json(path1+'/' +file_name)
    with open(path2, 'a', newline='') as csvfile:
            writer1 = csv.DictWriter(csvfile, fieldnames=stats.keys())
            writer1.writerow(analyze_diagram(file_name.replace('.json',''),file))

with open(path2, 'a', newline='') as csvfile:
        writer1 = csv.DictWriter(csvfile, fieldnames=stats.keys())
        writer1.writerow(final_stats)

# Step 1: Read all rows from the CSV
with open(path2, "r", newline='') as csvfile:
    reader = csv.DictReader(csvfile)
    rows = list(reader)

# Step 2: Sort rows by the 'total' column (convert to int for correct ordering)
rows.sort(key=lambda x: int(x['total']), reverse=False)  # reverse=True for descending

# Step 3: Write sorted data back to CSV
with open('Dataset/stats/sorted_stats_Books.csv', "w", newline='') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=reader.fieldnames)
    writer.writeheader()
    writer.writerows(rows)