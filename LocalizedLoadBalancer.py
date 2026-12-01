# Très bonne base de LoadBalancer: code propre, lisible, héritage correct de LoadBalancer,
# bonne gestion du seed et priorité bien posée sur les réplicas locaux RUNNING.
# Quelques pb à régler (notamment s'interdire les accés globaux comme précisé dans EF-02 )



import random

from sim.faas import LoadBalancer, FunctionRequest, FunctionReplica, FunctionState


class LocalizedLoadBalancer(LoadBalancer):

    def __init__(self, env, replicas, local_node_name, seed=None):
        super().__init__(env, replicas)

        # Nom du Node sur lequel se trouve le Load Balancer
        self.local_node_name = local_node_name

        # Générateur aléatoire

        # TODO : la stratégie de choix (aléatoire, least-loaded...) devrait plutôt être codée
        # dans une implémentation concrète (strategies/load_balancers/), plutot que dans la classe générique
        
        self.rng = random.Random(seed)

    def next_replica(self, request: FunctionRequest) -> FunctionReplica:

        # 1. Récupérer les replicas RUNNING de la fonction demandée

        # Problème (EF-02) : self.replicas contient tous les réplicas du cluster -> mieux vaut
        # modifier pour ne manipuler que les réplicas locaux au nœud (éviter l'accès global)

        running_replicas = self.get_running_replicas(request.name)

        # 2. Vérifier qu'il existe au moins un replica RUNNING
        if not running_replicas:

            # TODO : mieux vaudrait renvoyer None plutôt que lever ValueError,
            # afin que le Scheduler gère le cas (cold_start / forward / reject)
            
            raise ValueError(
                f"{request.name} : Aucun replica disponible en état RUNNING"
            )

        # 3. Garder uniquement les replicas situés sur le Node local
        local_replicas = [
            replica
            for replica in running_replicas
            if replica.node.name == self.local_node_name
        ]

        # 4. Si des replicas locaux existent, choisir parmi eux
        if local_replicas:
            return self.rng.choice(local_replicas)

        # 5. Sinon, choisir parmi les replicas des autres Nodes

        # Problème (EF-02) : Piocher dans tout le cluster donne une visibilité globale
        # et court-circuite le scheduler (cold_start / relais voisin + max_hops).
        # Plus tard, renvoyer None ici pour laisser le DecentralizedScheduler arbitrer.

        return self.rng.choice(running_replicas)