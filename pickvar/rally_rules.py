"""USA Pickleball 2026: landing, rally result, and side-out scoring are distinct.

Rules 7.E, 8.B/C/E, 10.A/B/C, 4.A and 5.B. Automatic estimates retain their
review flags; they are distinct from confirmed referee decisions.
"""
import math
from .court import COURT_W,COURT_L,NET_Y,NVZ_Y0,NVZ_Y1,signed_distance_in_court

RULE_SOURCE='https://usapickleball.org/docs/rules/USAP-Official-Rulebook.pdf'


def landing_rule(xy,shot_kind='unknown',target_half=None,target_column=None,uncertainty=.0,contact_radius=0.):
    x,y=map(float,xy);u=float(uncertainty)
    if not all(math.isfinite(v) for v in (x,y,u,contact_radius)):
        return {'verdict':'REVIEW','reason':'invalid_ground_point','rule':'8.E'}
    u=max(0.,u);radius=max(0.,float(contact_radius))
    # Outer court bounds describe the outer paint edges. Touching counts IN.
    distance=signed_distance_in_court(x,y)+radius
    if distance<-u:return {'verdict':'OUT','reason':'outside_court','rule':'8.C'}
    if abs(distance)<=u and u>0:return {'verdict':'REVIEW','reason':'line_uncertainty','rule':'8.E'}
    if shot_kind=='unknown' and NVZ_Y0-u-radius<=y<=NVZ_Y1+u+radius:
        return {'verdict':'REVIEW','reason':'serve_or_rally_context_unknown','rule':'7.E / 8.B'}
    if shot_kind=='serve':
        if target_half not in ('near','far') or target_column not in ('left','right'):
            return {'verdict':'REVIEW','reason':'serve_target_unknown','rule':'7.E'}
        if (target_half=='near' and y>NET_Y+u) or (target_half=='far' and y<NET_Y-u):
            return {'verdict':'OUT','reason':'wrong_service_court','rule':'7.E.1'}
        clearance=(NVZ_Y0-y if target_half=='near' else y-NVZ_Y1)-radius
        if clearance<=-u or (clearance==0 and u==0):return {'verdict':'OUT','reason':'serve_kitchen','rule':'7.E.2'}
        if clearance<=u:return {'verdict':'REVIEW','reason':'serve_kitchen_line_uncertainty','rule':'8.E'}
        # The whole two-inch centerline belongs to either service court.
        half_line=.0508/2
        column=(COURT_W/2+half_line-x if target_column=='left' else x-(COURT_W/2-half_line))+radius
        if column<-u:return {'verdict':'OUT','reason':'wrong_service_court','rule':'7.E.1'}
        if abs(column)<=u and u>0:return {'verdict':'REVIEW','reason':'service_center_line_uncertainty','rule':'8.E'}
    return {'verdict':'IN','reason':'inside_court','rule':'8.B'}


def rally_outcomes(events,mode='doubles',gap_s=4.,automatic=False):
    """A single IN bounce keeps play live. No winner from silence/end of clip."""
    rallies=[];current=None;last_hit=None;first_bounce=None;last_time=None;blocked=False
    serve_team=None;serve_stage=None
    def start(event):
        return {'id':len(rallies)+1,'start_t':event['t'],'end_t':event['t'],'status':'incomplete',
                'winner':None,'reason':'rally_in_progress','landings':[],'hit_frames':[],'rule_source':RULE_SOURCE}
    def finish(winner,reason,rule):
        current.update(status='estimated',winner=winner,reason=reason,rule=rule,requires_confirmation=not automatic,needs_review=bool(automatic))
    for e in sorted(events,key=lambda e:e['frame_exact']):
        if e['type'] not in ('hit','bounce') or (automatic and e.get('after_rally_end')):continue
        if current is None or (last_time is not None and e['t']-last_time>gap_s) or current.get('winner') or e.get('scene_id')!=current.get('scene_id'):
            if current is not None:rallies.append(current)
            current=start(e);current['scene_id']=e.get('scene_id');last_hit=None;first_bounce=None;blocked=False;serve_team=None;serve_stage=None
        current['end_t']=e['t'];last_time=e['t']
        if e['type']=='hit':
            current['hit_frames'].append(e['frame_exact'])
            label=e.get('player_label');team=('B' if (label=='P2' and mode=='singles') or label in ('P3','P4') else 'A') if label else None
            if e.get('fault') and e.get('rule_reason') in ('two_partners_hit','separate_double_hit') and team:
                finish('B' if team=='A' else 'A',e['rule_reason'],e['rule']);continue
            if e.get('shot_kind')=='serve' and (e.get('serve_confirmed') or automatic):
                serve_team=team;serve_stage='receive_bounce'
            elif serve_stage in ('receive_bounce','server_bounce') and not blocked:
                offender=(team==serve_team if serve_stage=='server_bounce' else team!=serve_team)
                if offender and (not automatic or e.get('fault') or last_hit and last_hit['event'].get('serve_confirmed')):
                    finish('B' if team=='A' else 'A','volley_before_required_bounce','10.A.1' if serve_stage=='receive_bounce' else '10.A.2')
                    continue
            elif serve_stage=='receive_hit' and team!=serve_team:serve_stage='server_bounce'
            elif serve_stage=='server_hit' and team==serve_team:serve_stage='open'
            last_hit={'team':team,'event':e};first_bounce=None
            # An inferred stroke can hide the actual hitter / preceding bounce.
            if team is None or (not automatic and (e.get('needs_review') or e.get('confidence')=='low')):blocked=True
            continue
        if e.get('ground_contact') not in (('confirmed','estimated') if automatic else ('confirmed',)):
            if e.get('ground_contact')!='rejected':blocked=True
            continue
        current['landings'].append({'t':e.get('ground_time',e['t']),'frame':e.get('ground_frame',e['frame']),'verdict':e.get('verdict','REVIEW')})
        if e.get('contact_history_incomplete'):blocked=True;first_bounce=None
        if blocked or last_hit is None:current['reason']='insufficient_rally_context';continue
        team=last_hit['team'];opponent='B' if team=='A' else 'A'
        if first_bounce is not None:
            # An OUT second bounce is still failure to return a first IN ball.
            finish(team,'double_bounce','10.B.1');continue
        if e.get('verdict')=='OUT':
            serve_fault=e.get('shot_kind')=='serve'
            own_side=e.get('rule_reason')=='ball_landed_on_hitter_side'
            finish(opponent,'serve_placement_fault' if serve_fault else 'ball_landed_on_hitter_side' if own_side else 'shot_out','7.E' if serve_fault else '10.C.2' if own_side else '10.C.1');continue
        if e.get('verdict')!='IN':blocked=True;current['reason']='landing_needs_review';continue
        xy=e.get('court_xy')
        hit_xy=last_hit['event'].get('player_court_xy')
        if xy is None or hit_xy is None:blocked=True;current['reason']='court_side_unknown';continue
        if (xy[1]<NET_Y)==(hit_xy[1]<NET_Y):finish(opponent,'ball_landed_on_hitter_side','10.C.2');continue
        if e.get('rule_reason') in ('serve_kitchen','wrong_service_court'):
            finish(opponent,'serve_placement_fault','7.E');continue
        if serve_stage=='receive_bounce':serve_stage='receive_hit'
        elif serve_stage=='server_bounce':serve_stage='server_hit'
        first_bounce=e
    if current is not None:rallies.append(current)
    return rallies


def preserve_rally_confirmations(previous,current,changed_times):
    """Keep unrelated reviewed rallies even if editing renumbers later rows."""
    preserved={}
    for rally in previous:
        signature=tuple(rally.get('hit_frames',()))
        affected=any(rally['start_t']-.15<=t<=rally['end_t']+.15 for t in changed_times) if signature else True
        if signature and not affected and rally.get('confirmed_winner') in ('A','B'):
            preserved[signature]=rally['confirmed_winner']
    for rally in current:
        winner=preserved.get(tuple(rally.get('hit_frames',())))
        if winner:rally['confirmed_winner']=winner
    return current


def score_confirmed_rallies(rallies,serving_team=None,mode='doubles',server_number=2,target_points=11):
    """Start a new match at 0-0; first doubles rotation has just one server."""
    scores={'A':0,'B':0};server=serving_team if serving_team in scores else None
    number=1 if mode=='singles' else server_number
    rows=[];game_winner=None
    for rally in rallies:
        winner=rally.get('confirmed_winner');row={'id':rally['id'],'serving_team':server,'server_number':number,'point_team':None}
        if game_winner is not None:
            row['status']='game_finished'
        elif winner not in scores or server is None:
            row['status']='needs_confirmation';server=None
        elif winner==server:
            scores[server]+=1;row.update(point_team=server,status='point')
            if scores[server]>=target_points and scores[server]-scores['B' if server=='A' else 'A']>=2:
                game_winner=server
        elif mode=='doubles' and number==1:
            number=2;row['status']='second_server'
        else:
            server='B' if server=='A' else 'A';number=1;row['status']='side_out'
        row['scores']=dict(scores);row['next_serving_team']=server;rows.append(row)
    return {'scores':scores,'serving_team':server,'server_number':number,'rallies':rows,'scoring':'side_out',
            'target_points':target_points,'game_winner':game_winner,'win_by':2}


def automatic_match(events,rallies,mode='doubles',target_points=11):
    """Provisional side-out score from the first actually inferred serve onward.

    A clip starting mid-rally cannot reveal the real initial server or score.
    That missing information never becomes a fabricated point.
    """
    serves=[e for e in events if e.get('shot_kind')=='serve' and e['type']=='hit' and e.get('team') in ('A','B')]
    first=serves[0] if serves else None
    eligible=[r for r in rallies if first and r['start_t']>=first['t']-.15]
    provisional=[dict(r,confirmed_winner=r.get('confirmed_winner') or r.get('winner')) for r in eligible]
    match=score_confirmed_rallies(provisional,first['team'] if first else None,mode,target_points=target_points)
    match.update(automatic=True,estimated=True,initial_context_available=bool(first))
    return match
