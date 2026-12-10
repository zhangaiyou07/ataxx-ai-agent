# Import necessary modules and classes
from agents.agent import Agent
from store import register_agent
import sys
import numpy as np
import time
from helpers import get_valid_moves, execute_move, check_endgame, get_directions

@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super(StudentAgent, self).__init__()
        self.name = "Hybrid_Frontier_Agent"
        self.corners = None
        self.directions = get_directions()
        
        # [Memoization] transposition table
        # Key: board.tobytes()
        # Value: (depth, score, flag, best_move)
        self.tt = {} 
        

    def step(self, chess_board, player, opponent):
        """
        Hybrid Logic:
        1. Alpha-Beta + Memoization (Speed & Depth)
        2. Frontier Heuristic (Solve blocked maps like watch_the_sides)
        3. Aggressive Move Ordering (Prioritize Clones/Captures)
        """
        start_time = time.time()
        self.node_count = 0
        
        # Stay safely under the 2-second limit, even on a slow CPU
        time_limit = 1.80
        
        # 1. Initialise corner positions
        if self.corners is None:
            size = chess_board.shape[0]
            self.corners = [(0, 0), (0, size - 1), (size - 1, 0), (size - 1, size - 1)]

        # 2. Get legal moves
        valid_moves = get_valid_moves(chess_board, player)
        if not valid_moves:
            return None
        if len(valid_moves) == 1:
            return valid_moves[0]

        best_move = valid_moves[0]
        
        # Keep the transposition table from growing without bound
        if len(self.tt) > 200000:
            self.tt.clear()

        try:
            # Iterative deepening
            for depth in range(1, 20):
                if time.time() - start_time > time_limit:
                    break
                
                current_best_move, score = self.minimax(
                    chess_board, depth, -float('inf'), float('inf'),
                    True, player, opponent, start_time, time_limit
                )
                
                if time.time() - start_time <= time_limit:
                    best_move = current_best_move
                else:
                    break
                    
        except TimeoutError:
            pass

        return best_move

    def minimax(self, board, depth, alpha, beta, is_maximizing, player, opponent, start_time, time_limit):
        # Time check
        if time.time() - start_time > time_limit:
            raise TimeoutError()

        # 1. Transposition-table lookup
        board_bytes = board.tobytes()
        tt_entry = self.tt.get(board_bytes)
        
        if tt_entry:
            tt_depth, tt_score, tt_flag, tt_move = tt_entry
            if tt_depth >= depth:
                if tt_flag == 0: return tt_move, tt_score
                elif tt_flag == 1: alpha = max(alpha, tt_score)
                elif tt_flag == 2: beta = min(beta, tt_score)
                if alpha >= beta: return tt_move, tt_score

        # 2. Terminal-state check
        is_end, p0_s, p1_s = check_endgame(board)
        if is_end:
            final_score = (p0_s - p1_s) if player == 1 else (p1_s - p0_s)
            return None, final_score * 100000 + (depth if final_score > 0 else -depth)

        # 3. Leaf evaluation
        if depth == 0:
            val = self.heuristic(board, player, opponent)
            self.tt[board_bytes] = (depth, val, 0, None)
            return None, val

        current_turn = player if is_maximizing else opponent
        valid_moves = get_valid_moves(board, current_turn)

        if not valid_moves:
            return self.minimax(board, depth - 1, alpha, beta, not is_maximizing, player, opponent, start_time, time_limit)

        # 4. Move ordering
        pv_move = tt_entry[3] if tt_entry else None
        ordered_moves = self.order_moves(board, valid_moves, current_turn, pv_move)
        
        best_move = ordered_moves[0]
        original_alpha = alpha
        
        if is_maximizing:
            max_eval = -float('inf')
            for move in ordered_moves:
                new_board = board.copy()
                execute_move(new_board, move, current_turn)
                _, eval_score = self.minimax(new_board, depth - 1, alpha, beta, False, player, opponent, start_time, time_limit)

                if eval_score > max_eval:
                    max_eval = eval_score
                    best_move = move
                
                alpha = max(alpha, eval_score)
                if beta <= alpha: break
            
            flag = 0
            if max_eval <= original_alpha: flag = 2
            elif max_eval >= beta: flag = 1
            self.tt[board_bytes] = (depth, max_eval, flag, best_move)
            return best_move, max_eval
        
        else:
            min_eval = float('inf')
            for move in ordered_moves:
                new_board = board.copy()
                execute_move(new_board, move, current_turn)
                _, eval_score = self.minimax(new_board, depth - 1, alpha, beta, True, player, opponent, start_time, time_limit)

                if eval_score < min_eval:
                    min_eval = eval_score
                    best_move = move
                
                beta = min(beta, eval_score)
                if beta <= alpha: break
            
            flag = 0
            if min_eval <= original_alpha: flag = 2
            elif min_eval >= beta: flag = 1
            self.tt[board_bytes] = (depth, min_eval, flag, best_move)
            return best_move, min_eval

    def heuristic(self, board, player, opponent):
        """
        Evaluation function, tuned for obstacle-heavy boards such as watch_the_sides and point4
        """
        # 1. Base score: piece difference (heavily weighted)
        p_count = np.sum(board == player)
        o_count = np.sum(board == opponent)
        score = (p_count - o_count) * 10

        # 2. Corners (moderate weight, so the agent doesn't over-focus on them on obstacle boards)
        for r, c in self.corners:
            val = board[r, c]
            if val == player:
                score += 30 # lowered from 80 for better balance
            elif val == opponent:
                score -= 30

        # 3. [Key improvement] Frontier mobility
        # On obstacle boards, a player that gets boxed in loses even with more pieces.
        # So we count the empty squares each side can reach: its "room to breathe".
        # A fast, vectorised approximation of mobility, ~100x faster than enumerating get_valid_moves.
        
        # --- frontier mobility ---
        empty_mask = (board == 0)
        p_mask = (board == player)
        o_mask = (board == opponent)
        
        # Count reachable empty squares using array slicing
        # Covers both clone moves (distance 1) and jump moves (distance 2)
        def count_mobility(piece_mask):
            reachable = np.zeros_like(board, dtype=bool)
            rows, cols = board.shape
            
            # Scan the 5x5 neighbourhood (offsets -2 to +2)
            for dr in [-2, -1, 0, 1, 2]:
                for dc in [-2, -1, 0, 1, 2]:
                    if dr == 0 and dc == 0: continue # skip the centre
                    
                    # Shift with slices so moves never wrap around the board edge
                    # Source slice (piece positions)
                    src_r0, src_r1 = max(0, -dr), min(rows, rows - dr)
                    src_c0, src_c1 = max(0, -dc), min(cols, cols - dc)
                    
                    # Destination slice (squares moved to)
                    dst_r0, dst_r1 = max(0, dr), min(rows, rows + dr)
                    dst_c0, dst_c1 = max(0, dc), min(cols, cols + dc)
                    
                    # If the slices are valid, OR them into the reachable mask
                    if src_r1 > src_r0 and src_c1 > src_c0:
                        reachable[dst_r0:dst_r1, dst_c0:dst_c1] |= piece_mask[src_r0:src_r1, src_c0:src_c1]
            
            # Only empty squares count as mobility
            return np.sum(reachable & empty_mask)

        p_mobility = count_mobility(p_mask)
        o_mobility = count_mobility(o_mask)

        # Frontier matters a lot on obstacle boards: it prevents getting boxed in
        score += (p_mobility - o_mobility) * 10
        # --- end frontier mobility ---

        return score

    def order_moves(self, board, moves, player, pv_move=None):
        """
        Move-ordering priority:
        PV > Corner > Capture > Clone > Jump
        """
        def move_score(move):
            if pv_move and move == pv_move:
                return 100000

            src, dest = move.get_src(), move.get_dest()
            r, c = dest
            score = 0

            # 1. Corners
            if (r,c) in self.corners:
                score += 80 

            # 2. Captures (high priority)
            # On obstacle boards, converting opponent pieces opens space and matters more than cloning
            # Simple numpy slice check
            r_min, r_max = max(0, r - 1), min(board.shape[0], r + 2)
            c_min, c_max = max(0, c - 1), min(board.shape[1], c + 2)
            
            # Count adjacent opponent pieces
            opp_id = 3 - player
            neighborhood = board[r_min:r_max, c_min:c_max]
            capture_count = np.sum(neighborhood == opp_id)
            
            if capture_count > 0:
                score += 50 * capture_count # strong bonus for captures

            # 3. Clone moves
            dist = max(abs(src[0] - r), abs(src[1] - c))
            if dist == 1:
                score += 20
            
            return score

        return sorted(moves, key=move_score, reverse=True)