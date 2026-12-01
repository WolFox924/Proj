"""
BROUILLON — Ébauche basique et pas terminée d'un scheduler localisé sur UN nœud (1 instance par nœud).
Les stratégies (aléatoire, heuristique, ML) hériteront de cette classe dans `strategies/schedulers/`.

Inspiré de :
- examples/custom_scheduler/main.py : structure simple d'un scheduler custom branché sur `env`
- sim/faas/core.py                  : `FunctionRequest` et principe du `LoadBalancer` (réplicas RUNNING)
- sim/topology.py & ether/topology.py : parcours du graphe `Topology` (`find_node`, `neighbors`, exclusion de `"registry"`)
- sim/core.py & sim/skippy.py       : accès aux ressources d'un nœud via `env.cluster.get_node(...).allocatable`
- decentralized/docs/Cahier_des_Charges_Biblio.tex : EF-01 (BFS), EF-02 (vue locale), EF-04/05 (warm-start, max_hops)

Utilisés :
- abc.ABC / @abstractmethod -> oblige les sous-classes à implémenter `choose_action()`
- deque / ether.core.Node   -> file FIFO (BFS) + type d'un nœud de calcul dans Ether
"""

import abc                            # permet de définir une classe abstraite (modèle à compléter)
from collections import deque         # file FIFO rapide (.popleft()) pour le parcours BFS
from ether.core import Node           # classe d'un vrai nœud de calcul dans le graphe Ether
from sim.core import Environment      # environnement SimPy/faas-sim partagé par la simulation
from sim.faas import FunctionRequest  # requête FaaS reçue (contient notamment .name)


class DecentralizedScheduler(abc.ABC):
    """Scheduler local (vue du nœud + voisins directs) relié à un load balancer local hypothétique."""

    def __init__(self, env: Environment, node_name: str, load_balancer=None):
        self.env = env                              # garde l'accès au temps simulé, à la topologie et au cluster
        self.node_name = node_name                  # identifiant unique du nœud sur lequel tourne ce scheduler
        self.load_balancer = load_balancer          # load balancer local (devra fournir next_local_replica(request))
        self.neighbors = self.discover_neighbors()  # liste des noms des voisins directs découverts par BFS (EF-01)
        self.history = []                           # journal des décisions prises par ce nœud (lu par console.py)

    def discover_neighbors(self):
        """Parcours BFS local sur env.topology (ignore registry et frontière internet)."""
        start = self.env.topology.find_node(self.node_name)       # récupère l'objet Node Ether de CE nœud
        seen = {start}                                            # ensemble des sommets déjà visités (évite les boucles)
        queue = deque([start] if start else [])                   # file BFS initialisée avec ce nœud (vide si introuvable)
        neighbors = []                                            # noms des voisins de calcul trouvés
        while queue:                                              # tant qu'il reste des équipements réseau à explorer
            cur = queue.popleft()                                 # extrait le prochain sommet de la file
            for n in self.env.topology.neighbors(cur):            # parcourt les voisins directs dans le graphe NetworkX/Ether
                if n in seen:                                     # déjà vu -> on l'ignore
                    continue
                if isinstance(n, str) and n.startswith("internet"):  # frontière WAN -> on ne sort pas de la cellule locale
                    continue
                seen.add(n)                                       # marque ce sommet comme visité
                if isinstance(n, Node):                           # si c'est un nœud de calcul (et pas un câble/switch)
                    if n.name != "registry":                      # exclut le registre Docker global (sim/topology.py)
                        neighbors.append(n.name)                  # ajoute le voisin trouvé (sans continuer derrière lui)
                else:
                    queue.append(n)                               # équipement réseau passif (Link/switch) -> on le traverse
        return neighbors                                          # renvoie uniquement les noms des voisins directs

    def local_cpu_free(self):
        """CPU libre (mCPU) uniquement sur CE nœud (visibilité locale EF-02)."""
        node = self.env.cluster.get_node(self.node_name)          # récupère le nœud Skippy correspondant à CE nœud
        return node.allocatable.cpu_millis                        # renvoie son CPU encore disponible en millicores

    def handle(self, request: FunctionRequest, hop_count: int = 0, max_hops: int = 3):
        """Arbitre localement : warm local, cold_start, forward vers un voisin ou reject."""
        action, target = "reject", None                           # décision par défaut si aucune option ne convient
        if self.load_balancer and self.load_balancer.next_local_replica(request):  # réplica RUNNING déjà chaud ici ?
            action = "warm"                                       # priorité absolue au warm-start local (EF-04)
        elif hop_count < max_hops:                                # plafond de sauts anti-boucle pas encore atteint ? (EF-05)
            choice = self.choose_action(request)                  # demande à la stratégie concrète quoi faire
            if choice == "cold_start":                            # la stratégie choisit de démarrer un pod localement
                action = "cold_start"
            elif choice in self.neighbors:                        # la stratégie choisit un voisin direct valide
                action, target = "forward", choice                # on relaiera la requête vers ce voisin

        decision = {                                              # dictionnaire simple résumant la décision (pour console.py)
            "time": self.env.now,                                 # instant SimPy de la décision
            "node": self.node_name,                               # nœud qui a décidé
            "function": request.name,                             # nom de la fonction demandée
            "action": action,                                     # "warm", "cold_start", "forward" ou "reject"
            "target": target,                                     # nom du voisin cible si "forward", sinon None
            "hops": hop_count,                                    # nombre de sauts déjà effectués par la requête
        }
        self.history.append(decision)                             # archive la décision dans l'historique du nœud
        # TODO (équipe) : collisions (verrou SimPy), exécution (env.faas), relais + latence réseau
        return decision                                           # renvoie la décision prise

    @abc.abstractmethod                                           # interdit d'instancier DecentralizedScheduler sans surcharger cette méthode
    def choose_action(self, request: FunctionRequest):
        """À implémenter : retourne 'cold_start', un nom dans self.neighbors, ou None (rejet)."""
        ...                                                       
